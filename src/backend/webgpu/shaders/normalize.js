// The kernels of the composite ops variance, normalize and normalizeGrad
// (ops/definitions/composite/normalize.js) for float32, made of the group sums of groups.js. They calculate
// in f32 in their own order, which is within the precision promised on a GPU of the
// decomposition. Other dtypes are lowered to the decomposition by the compiler.

import { sizeOf } from "../../../core/graph/shape.js";
import { broadcastSteps, exactF32, offsetExpression } from "../wgsl/index.js";
import { groupLayout, groupSums, perItem } from "./groups.js";

// The sums for the mean and the variance of each group of input0: of x into scratch[0 ...], and
// of the squared distances from the mean into scratch[groups ...]; partial sums after them.
function statisticsPasses(layout, inputCount, maxWorkgroups) {
    const partials = 2 * layout.groups;
    return [
        ...groupSums(layout, inputCount, { "terms": ["input0[at]"], "stats": 0, partials }, maxWorkgroups),
        ...groupSums(layout, inputCount, {
            "terms": ["deviation * deviation"],
            "setup": [`let deviation = input0[at] - scratch[g] / ${layout.size}.0;`],
            "stats": layout.groups,
            partials
        }, maxWorkgroups)
    ];
}

// Scratch memory of a group kernel, in bytes: `perGroup` sums of each group, and the partial
// sums of `terms` terms per chunk.
const scratchOf = (layout, perGroup, terms) => 4 * (perGroup * layout.groups + (layout.chunks > 1 ? terms * layout.groups * layout.chunks : 0));

// The variance of each group; of no elements 0 / 0, NaN, as on the host, which a GPU's division
// need not make (llvmpipe makes 0): written as its bits, from a value the shader computes (item &
// 0u is 0).
export function varianceShader(node, target) {
    const [x] = node.inputs;
    const layout = groupLayout(x, node.attrs.axes);
    const value = layout.size === 0 ? "bitcast<f32>(0x7fc00000u | (item & 0u))" : `scratch[${layout.groups}u + item] / ${layout.size}.0`;
    return {
        "passes": [
            ...statisticsPasses(layout, 1, target.maxWorkgroups),
            perItem(1, layout.groups, [`output0[item] = ${value};`], target.maxWorkgroups)
        ],
        "scratch": scratchOf(layout, 2, 1)
    };
}

// (x - mean) / sqrt(variance + epsilon) * scale + offset: the statistics, then one invocation
// per element.
export function normalizeShader(node, target) {
    const [x, scale, offset] = node.inputs;
    const layout = groupLayout(x, node.attrs.axes);
    const at = (input) => offsetExpression("i", x.shape, broadcastSteps(input.shape, x.shape));
    return {
        "passes": [
            ...statisticsPasses(layout, 3, target.maxWorkgroups),
            perItem(3, sizeOf(x.shape), [
                "let i = item;",
                `let g = ${layout.groupOf};`,
                `let mean = scratch[g] / ${layout.size}.0;`,
                `let variance = scratch[${layout.groups}u + g] / ${layout.size}.0;`,
                `output0[i] = (input0[i] - mean) / sqrt(variance + ${exactF32(node.attrs.epsilon)}) * input1[${at(scale)}] + input2[${at(offset)}];`
            ], target.maxWorkgroups)
        ],
        "scratch": scratchOf(layout, 2, 1)
    };
}

// (h - mean(h) - y * mean(h * y)) / sqrt(variance + epsilon), with h = gradient * scale and y the
// normalized x; the mean and variance of x come in (inputs 3 and 4). The sums of h and h * y of
// each group, then one invocation per element.
export function normalizeGradShader(node, target) {
    const [x, scale, , mean, variance] = node.inputs;
    const layout = groupLayout(x, node.attrs.axes);
    const element = (index) => {
        const at = (input) => offsetExpression(index, x.shape, broadcastSteps(input.shape, x.shape));
        return [
            `let h = input2[${index}] * input1[${at(scale)}];`,
            `let reciprocal = 1.0 / sqrt(input4[${at(variance)}] + ${exactF32(node.attrs.epsilon)});`,
            `let normalized = (input0[${index}] - input3[${at(mean)}]) * reciprocal;`
        ];
    };
    return {
        "passes": [
            ...groupSums(layout, 5, { "terms": ["h", "h * normalized"], "setup": element("at"), "stats": 0, "partials": 2 * layout.groups }, target.maxWorkgroups),
            perItem(5, sizeOf(x.shape), [
                "let i = item;",
                `let g = ${layout.groupOf};`,
                ...element("i"),
                `output0[i] = reciprocal * (h - scratch[g * 2u] / ${layout.size}.0 - normalized * scratch[g * 2u + 1u] / ${layout.size}.0);`
            ], target.maxWorkgroups)
        ],
        "scratch": scratchOf(layout, 2, 2)
    };
}
