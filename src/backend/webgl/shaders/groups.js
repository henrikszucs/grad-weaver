// Groups of elements on WebGL: the elements of a reduction that share their index along the kept
// axes (groupLayout()), which reductions and normalizations work on, and the kernels of the
// composite ops softmax, logSoftmax and reduceMaxGrad. A pixel computes one element, and WebGL has
// no shared memory, so a kernel that needs a statistic of each group (or row) draws it into its
// own texture first ("scratch"), a pixel per group, then draws the result from it. float32 only;
// it calculates in its own order, within the precision promised on a GPU of the decomposition.

import { normalizeAxes, normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import { keptSteps, stridesOf } from "../../../ops/reference/util.js";
import { Glsl, inputsOf, offset } from "../glsl/index.js";

/**
 * The groups of a reduction over `axes` of a shape: how many, their size, and GLSL offsets in a
 * Glsl's dialect: base(g), that of the first element of group g; element(e), that of its element
 * e from there; groupOf(i), the group of element i.
 */
export function groupLayout(glsl, shape, axes) {
    const reduced = new Set(normalizeAxes(axes, shape.length));
    const strides = stridesOf(shape);
    const keptAxes = shape.map((_, axis) => axis).filter((axis) => !reduced.has(axis));
    const reducedAxes = [...reduced];
    const keptShape = keptAxes.map((axis) => shape[axis]);
    const reducedShape = reducedAxes.map((axis) => shape[axis]);
    return {
        "groups": sizeOf(keptShape),
        "size": sizeOf(reducedShape),
        "base": (group) => offset(glsl, group, keptShape, keptAxes.map((axis) => strides[axis])),
        "element": (element) => offset(glsl, element, reducedShape, reducedAxes.map((axis) => strides[axis])),
        "groupOf": (index) => offset(glsl, index, shape, keptSteps(shape, reduced))
    };
}

// A pass of a group kernel: the source of `glsl`, reading `inputs` ({ count, dtype } each, with
// their names for passesKernel()), drawing `count` float32 values into `output`.
export function pass(glsl, { inputs, count, body, value, output }) {
    return {
        "source": glsl.source({ "inputs": inputs.map(([, input]) => input), count, body, "results": [{ value, "dtype": "float32" }] }),
        "inputs": inputs.map(([name]) => name),
        output
    };
}

// The scratch texture of `count` values, as an input of a pass.
export const scratchInput = (count) => ["scratch", { count, "dtype": "float32" }];

/**
 * softmax and logSoftmax along an axis: first the largest value and the sum of the exps of the
 * shifted values of each row (two values a row), then each element from them.
 */
export function softmaxPasses(node, target) {
    const [x] = node.inputs;
    const along = normalizeAxis(node.attrs.axis, x.shape.length);
    const length = x.shape[along];
    const inner = sizeOf(x.shape.slice(along + 1));
    const rows = sizeOf(x.shape) / length;
    const input = [0, inputsOf(node)[0]];
    const statistics = new Glsl(target);
    const index = statistics.index;
    const at = (glsl, base, k) => glsl.code`input0_at(${base} + ${k} * ${inner})`;
    const first = pass(statistics, {
        "inputs": [input],
        "count": 2 * rows,
        "body": [
            `${index} r = ${statistics.div("i", 2)};`,
            statistics.code`${index} base = ${statistics.div("r", inner)} * ${length * inner} + ${statistics.mod("r", inner)};`,
            `float largest = ${at(statistics, "base", 0)};`,
            `${statistics.loop("k", length)} {`,
            `    largest = ${statistics.use("maxF32")}(largest, ${at(statistics, "base", "k")});`,
            "}",
            "float result = largest;",
            statistics.code`if (${statistics.mod("i", 2)} == ${1}) {`,
            "    result = 0.0;",
            `    ${statistics.loop("k", length)} {`,
            `        result += ${statistics.use("expF32")}(${at(statistics, "base", "k")} - largest);`,
            "    }",
            "}"
        ],
        "value": "result",
        "output": "scratch"
    });
    const elements = new Glsl(target);
    const row = elements.code`${elements.div("i", length * inner)} * ${inner} + ${elements.mod("i", inner)}`;
    const second = pass(elements, {
        "inputs": [input, scratchInput(2 * rows)],
        "count": sizeOf(x.shape),
        "body": [
            `${elements.index} r = ${row};`,
            elements.code`float shifted = input0_at(i) - input1_at(r * ${2});`,
            elements.code`float sum = input1_at(r * ${2} + ${1});`
        ],
        "value": node.op === "logSoftmax" ? `shifted - ${elements.use("logF32")}(sum)` : `${elements.use("expF32")}(shifted) / sum`,
        "output": "result"
    });
    return { "passes": [first, second], "scratch": 2 * rows };
}

/**
 * reduceMaxGrad, the gradient of reduceMax (max pooling's among them): first how many elements of
 * each group no other is larger than (y is the largest), then each element's share of its group's
 * gradient, as the decomposition's 1 - (y > x): NaN and ties count.
 */
export function reduceMaxGradPasses(node, target) {
    const [x, y, gradient] = inputsOf(node);
    const ties = new Glsl(target);
    const groups = groupLayout(ties, node.inputs[0].shape, node.attrs.axes);
    const first = pass(ties, {
        "inputs": [[0, x], [1, y]],
        "count": groups.groups,
        "body": [
            `${ties.index} base = ${groups.base("i")};`,
            "float largest = input1_at(i);",
            "float count = 0.0;",
            `${ties.loop("e", groups.size)} {`,
            `    count += largest > input0_at(base + ${groups.element("e")}) ? 0.0 : 1.0;`,
            "}"
        ],
        "value": "count",
        "output": "scratch"
    });
    const shares = new Glsl(target);
    const layout = groupLayout(shares, node.inputs[0].shape, node.attrs.axes);
    const second = pass(shares, {
        "inputs": [[0, x], [1, y], [2, gradient], scratchInput(groups.groups)],
        "count": x.count,
        "body": [
            `${shares.index} g = ${layout.groupOf("i")};`,
            "float largest = input1_at(g) > input0_at(i) ? 0.0 : 1.0;"
        ],
        "value": "input2_at(g) * largest / input3_at(g)",
        "output": "result"
    });
    return { "passes": [first, second], "scratch": groups.groups };
}
