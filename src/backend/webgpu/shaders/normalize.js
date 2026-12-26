// The kernels of the composite ops variance, normalize and normalizeGrad
// (ops/definitions/composite/normalize.js) for float32, made of the group sums of groups.js. They calculate
// in f32 in their own order, which is within the precision promised on a GPU of the
// decomposition. Other dtypes are lowered to the decomposition by the compiler.

import { sizeOf } from "../../../core/graph/shape.js";
import { broadcastSteps, exactF32, gridFor, offsetExpression, shaderFor, usesOf } from "../wgsl/index.js";
import { F32_INPUT, groupLayout, groupPass, groupSums, namesOf, perItem } from "./groups.js";
import { onePass } from "./last-workgroup.js";
import { momentsOnePass, momentsPasses } from "./moments.js";

// The sums for the mean and the variance of each group of input0: of x into scratch[0 ...], and
// of the squared distances from the mean into scratch[groups ...]; partial sums after them. Groups
// that a workgroup or more sum take one pass (moments.js); small ones, which one invocation sums
// from what the cache holds, two.
function statisticsPasses(layout, inputCount, maxWorkgroups, input0 = F32_INPUT) {
    const partials = 2 * layout.groups;
    if (layout.columns !== null || layout.chunks > 1) {
        return momentsPasses(layout, inputCount, { "stats": 0, partials, input0 }, maxWorkgroups);
    }
    return [
        ...groupSums(layout, inputCount, { "terms": [input0.read("at")], "stats": 0, partials, input0 }, maxWorkgroups),
        ...groupSums(layout, inputCount, {
            "terms": ["deviation * deviation"],
            "setup": [`let deviation = ${input0.read("at")} - scratch[g] / ${layout.size}.0;`],
            "stats": layout.groups,
            partials,
            input0
        }, maxWorkgroups)
    ];
}

// For groups small enough that one workgroup adds each up (groupLayout()'s one chunk): one pass, a
// workgroup of GROUP_WIDTH invocations per group, which add up the group, then its squared
// distances from the mean, each in a tree in workgroup memory, then run `apply` (lines, with `at`
// the offset of an element and `mean`, `variance`) on the group's elements or once (`each` false,
// by the first invocation). The three passes of a LayerNormalization took 12 us each at
// shakespeare's sizes (the inference-speed plan).
const GROUP_WIDTH = 64;

function smallGroupPass(layout, inputCount, apply, maxWorkgroups, each = true, input0 = F32_INPUT) {
    const grid = gridFor(layout.groups, 1, maxWorkgroups);
    const over = (lines) => [
        "if (valid) {",
        `    for (var e = local.x; e < ${layout.size}u; e += ${GROUP_WIDTH}u) {`,
        `        let at = base + ${layout.element};`,
        ...lines.map((line) => `        ${line}`),
        "    }",
        "}"
    ];
    const total = (name) => [
        `partial[local.x] = ${name};`,
        "workgroupBarrier();",
        `for (var half = ${GROUP_WIDTH / 2}u; half > 0u; half = half / 2u) {`,
        "    if (local.x < half) {",
        "        partial[local.x] += partial[local.x + half];",
        "    }",
        "    workgroupBarrier();",
        "}"
    ];
    const head = [`@compute @workgroup_size(${GROUP_WIDTH})`, "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {", ...usesOf(namesOf(inputCount))];
    return groupPass(inputCount, [`var<workgroup> partial: array<f32, ${GROUP_WIDTH}>;`], head, [
        `let g = group.x + group.y * ${grid.stride}u;`,
        `let valid = g < ${layout.groups}u;`,
        `let base = ${layout.base};`,
        "var sum = 0.0;",
        ...over([`sum += ${input0.read("at")};`]),
        ...total("sum"),
        `let mean = partial[0] / ${layout.size}.0;`,
        "workgroupBarrier();",
        "var squares = 0.0;",
        ...over([`let deviation = ${input0.read("at")} - mean;`, "squares += deviation * deviation;"]),
        ...total("squares"),
        `let variance = partial[0] / ${layout.size}.0;`,
        ...(each ? over(apply) : ["if (valid && local.x == 0u) {", ...apply.map((line) => `    ${line}`), "}"])
    ], grid.workgroups, layout.groups, input0);
}

// For groups that one workgroup adds up, as smallGroupPass(): one pass, a workgroup of GROUP_WIDTH
// invocations per group, which add up `terms` (WGSL of the element at `at`, after the lines
// `setup`) over the group together, each in a tree in workgroup memory, then run `apply` (lines,
// with `at` and the sums `total0`, `total1`, ...) on the group's elements. normalizeGrad's sums
// took a pass of one invocation a group, which read the group's elements one after another, and
// then a pass of one an element: ConvNeXt-Tiny's layer normalizations' gradient (groups of 96 to
// 768 channels) took 2.3 times as long on "cuda" as on "vulkan", whose compiler made more of it.
function groupSumsPass(layout, inputCount, { setup, terms }, apply, maxWorkgroups) {
    const grid = gridFor(layout.groups, 1, maxWorkgroups);
    const over = (lines) => [
        "if (valid) {",
        `    for (var e = local.x; e < ${layout.size}u; e += ${GROUP_WIDTH}u) {`,
        `        let at = base + ${layout.element};`,
        ...lines.map((line) => `        ${line}`),
        "    }",
        "}"
    ];
    const partials = terms.map((_, t) => `partial${t}`);
    const head = [`@compute @workgroup_size(${GROUP_WIDTH})`, "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {", ...usesOf(namesOf(inputCount))];
    return groupPass(inputCount, partials.map((name) => `var<workgroup> ${name}: array<f32, ${GROUP_WIDTH}>;`), head, [
        `let g = group.x + group.y * ${grid.stride}u;`,
        `let valid = g < ${layout.groups}u;`,
        `let base = ${layout.base};`,
        ...terms.map((_, t) => `var sum${t} = 0.0;`),
        ...over([...setup, ...terms.map((term, t) => `sum${t} += ${term};`)]),
        ...partials.map((name, t) => `${name}[local.x] = sum${t};`),
        "workgroupBarrier();",
        `for (var half = ${GROUP_WIDTH / 2}u; half > 0u; half = half / 2u) {`,
        "    if (local.x < half) {",
        ...partials.map((name) => `        ${name}[local.x] += ${name}[local.x + half];`),
        "    }",
        "    workgroupBarrier();",
        "}",
        ...partials.map((name, t) => `let total${t} = ${name}[0];`),
        ...over(apply)
    ], grid.workgroups, layout.groups);
}

// Scratch memory of a group kernel, in bytes: `perGroup` sums of each group, and the partial
// sums of `terms` terms per chunk.
const scratchOf = (layout, perGroup, terms) => 4 * (perGroup * layout.groups + (layout.chunks > 1 ? terms * layout.groups * layout.chunks : 0));

// The variance of each group; of no elements 0 / 0, NaN, as on the host, which a GPU's division
// need not make (llvmpipe makes 0): written as its bits, from a value the shader computes (item &
// 0u is 0).
export function variancePasses(node, target) {
    const [x] = node.inputs;
    const layout = groupLayout(x, node.attrs.axes);
    // x as it is stored, widened as it is read: float32, or the bfloat16 of reduceWidened's variance.
    const shader = shaderFor(target);
    const input0 = x.dtype === "float32" ? F32_INPUT : { "storage": shader.layout(x.dtype).storage, "read": (at) => shader.load(`input0[${at}]`, x.dtype) };
    // Groups of no elements: NaN, as the host's 0 / 0, written as such (llvmpipe's division makes
    // 0 of it), before any pass of statistics: the one pass of a device with the fence wrote
    // nothing for them, and the result was whatever its memory held.
    if (layout.size === 0) {
        return { "passes": [perItem(1, layout.groups, ["output0[item] = bitcast<f32>(0x7fc00000u | (item & 0u));"], target.maxWorkgroups, input0)], "scratch": 4 };
    }
    if (layout.chunks === 1 && layout.columns === null) {
        return { "passes": [smallGroupPass(layout, 1, ["output0[g] = variance;"], target.maxWorkgroups, false, input0)], "scratch": 4 };
    }
    // Groups of a workgroup or more in one pass where the device can (moments.js): the variance
    // written by the workgroup that merges a group's moments.
    if (onePass(target, "f32", 2)) {
        return momentsOnePass(layout, 1, { input0, "finish": (from, g) => [`output0[${g}] = ${from.m2} / ${layout.size}.0;`] }, target.maxWorkgroups);
    }
    return {
        "passes": [
            ...statisticsPasses(layout, 1, target.maxWorkgroups, input0),
            perItem(1, layout.groups, [`output0[item] = scratch[${layout.groups}u + item] / ${layout.size}.0;`], target.maxWorkgroups, input0)
        ],
        "scratch": scratchOf(layout, 2, 3)
    };
}

// (x - mean) / sqrt(variance + epsilon) * scale + offset: the statistics, then one invocation
// per element.
export function normalizePasses(node, target) {
    const [x, scale, offset] = node.inputs;
    const layout = groupLayout(x, node.attrs.axes);
    const at = (input) => offsetExpression("i", x.shape, broadcastSteps(input.shape, x.shape));
    const epsilon = exactF32(node.attrs.epsilon);
    if (layout.chunks === 1 && layout.columns === null && layout.size > 0) {
        const apply = ["let i = at;", `output0[i] = (input0[i] - mean) / sqrt(variance + ${epsilon}) * input1[${at(scale)}] + input2[${at(offset)}];`];
        return { "passes": [smallGroupPass(layout, 3, apply, target.maxWorkgroups)], "scratch": 4 };
    }
    return {
        "passes": [
            ...statisticsPasses(layout, 3, target.maxWorkgroups),
            perItem(3, sizeOf(x.shape), [
                "let i = item;",
                `let g = ${layout.groupOf};`,
                `let mean = scratch[g] / ${layout.size}.0;`,
                `let variance = scratch[${layout.groups}u + g] / ${layout.size}.0;`,
                `output0[i] = (input0[i] - mean) / sqrt(variance + ${epsilon}) * input1[${at(scale)}] + input2[${at(offset)}];`
            ], target.maxWorkgroups)
        ],
        "scratch": scratchOf(layout, 2, 3)
    };
}

// (h - mean(h) - y * mean(h * y)) / sqrt(variance + epsilon), with h = gradient * scale and y the
// normalized x; the mean and variance of x come in (inputs 3 and 4). The sums of h and h * y of
// each group, then one invocation per element; groups that one workgroup adds up in one pass.
export function normalizeGradPasses(node, target) {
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
    if (layout.chunks === 1 && layout.columns === null && layout.size > 0) {
        const apply = [...element("at"), `output0[at] = reciprocal * (h - total0 / ${layout.size}.0 - normalized * total1 / ${layout.size}.0);`];
        return { "passes": [groupSumsPass(layout, 5, { "setup": element("at"), "terms": ["h", "h * normalized"] }, apply, target.maxWorkgroups)], "scratch": 4 };
    }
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
