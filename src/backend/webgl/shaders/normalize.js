// The kernels of the composite ops variance, normalize and normalizeGrad on WebGL
// (ops/definitions/composite/normalize.js), for float32, from the groups of groups.js: a pixel per
// group computes its statistics, in two loops over its elements (the mean, then the squared
// distances from it); normalize and normalizeGrad draw them into their own texture first, then
// each element from them (whose draws normalize-split.js shares, for few long groups). They calculate in their own order, within the precision promised on a
// GPU of the decomposition. Other dtypes are lowered to the decomposition by the compiler.

import { sizeOf } from "../../../core/graph/shape.js";
import { broadcastSteps } from "../../../ops/reference/util.js";
import { exactFloat, Glsl, inputsOf, offset } from "../glsl/index.js";
import { groupLayout, pass, scratchInput } from "./groups.js";

// Lines that set `mean` and `variance` of the group at `base` of input0, `size` elements. The
// variance of no elements is 0 / 0, NaN, as on the host, which a GPU's division need not make.
function statistics(glsl, groups) {
    const at = `input0_at(base + ${groups.element("e")})`;
    return [
        "float mean = 0.0;",
        `${glsl.loop("e", groups.size)} {`,
        `    mean += ${at};`,
        "}",
        `mean = mean / ${groups.size}.0;`,
        "float variance = 0.0;",
        `${glsl.loop("e", groups.size)} {`,
        `    float deviation = ${at} - mean;`,
        "    variance += deviation * deviation;",
        "}",
        groups.size === 0 ? `variance = ${glsl.use("notANumber")}();` : `variance = variance / ${groups.size}.0;`
    ];
}

// The variance of each group: one pass, a pixel per group.
export function variancePasses(node, target) {
    const glsl = new Glsl(target);
    const groups = groupLayout(glsl, node.inputs[0].shape, node.attrs.axes);
    return {
        "passes": [pass(glsl, {
            "inputs": [[0, inputsOf(node)[0]]],
            "count": groups.groups,
            "body": [`${glsl.index} base = ${groups.base("i")};`, ...statistics(glsl, groups)],
            "value": "variance",
            "output": "result"
        })]
    };
}

// The offset in an input that broadcasts to x of x's element at `index`.
const broadcastAt = (glsl, index, input, x) => offset(glsl, index, x.shape, broadcastSteps(input.shape, x.shape));

// (x - mean) / sqrt(variance + epsilon) * scale + offset: the mean and variance of each group (two
// values a group), then each element.
export function normalizePasses(node, target) {
    const [x] = node.inputs;
    const inputs = inputsOf(node);
    const first = new Glsl(target);
    const groups = groupLayout(first, x.shape, node.attrs.axes);
    const stats = pass(first, {
        "inputs": [[0, inputs[0]]],
        "count": 2 * groups.groups,
        "body": [
            `${first.index} base = ${groups.base(first.div("i", 2))};`,
            ...statistics(first, groups),
            first.code`float result = ${first.mod("i", 2)} == ${0} ? mean : variance;`
        ],
        "value": "result",
        "output": "scratch0"
    });
    return { "passes": [stats, normalizeElements(node, target, scratchInput(2 * groups.groups))], "scratch": [{ "count": 2 * groups.groups }] };
}

/**
 * normalize's last draw: each element from the mean and variance of its group, two values a
 * group in the texture `statistics` (a pass's input: [name, { count, dtype }]).
 */
export function normalizeElements(node, target, statistics) {
    const [x, scale, shift] = node.inputs;
    const inputs = inputsOf(node);
    const glsl = new Glsl(target);
    const layout = groupLayout(glsl, x.shape, node.attrs.axes);
    return pass(glsl, {
        "inputs": [[0, inputs[0]], [1, inputs[1]], [2, inputs[2]], statistics],
        "count": sizeOf(x.shape),
        "body": [
            `${glsl.index} g = ${layout.groupOf("i")};`,
            glsl.code`float mean = input3_at(g * ${2});`,
            glsl.code`float variance = input3_at(g * ${2} + ${1});`
        ],
        "value": `(input0_at(i) - mean) / sqrt(variance + ${exactFloat(node.attrs.epsilon, glsl.version)}) * input1_at(${broadcastAt(glsl, "i", scale, x)}) + input2_at(${broadcastAt(glsl, "i", shift, x)})`,
        "output": "result"
    });
}

// Lines of normalizeGrad that set h, reciprocal and normalized for the element of x at `index`.
export function gradientElement(node, glsl, index) {
    const [x, scale, , mean, variance] = node.inputs;
    return [
        `float h = input2_at(${index}) * input1_at(${broadcastAt(glsl, index, scale, x)});`,
        `float reciprocal = 1.0 / sqrt(input4_at(${broadcastAt(glsl, index, variance, x)}) + ${exactFloat(node.attrs.epsilon, glsl.version)});`,
        `float normalized = (input0_at(${index}) - input3_at(${broadcastAt(glsl, index, mean, x)})) * reciprocal;`
    ];
}

/**
 * normalizeGrad: (h - mean(h) - y * mean(h * y)) / sqrt(variance + epsilon), with h = gradient *
 * scale and y the normalized x, whose mean and variance come in (inputs 3 and 4). The sums of h
 * and of h * y of each group (two values a group), then each element.
 */
export function normalizeGradPasses(node, target) {
    const [x] = node.inputs;
    const all = inputsOf(node).map((input, index) => [index, input]);
    const first = new Glsl(target);
    const groups = groupLayout(first, x.shape, node.attrs.axes);
    const sums = pass(first, {
        "inputs": all,
        "count": 2 * groups.groups,
        "body": [
            `${first.index} base = ${groups.base(first.div("i", 2))};`,
            first.code`bool product = ${first.mod("i", 2)} == ${1};`,
            "float sum = 0.0;",
            `${first.loop("e", groups.size)} {`,
            `    ${first.index} at = base + ${groups.element("e")};`,
            ...gradientElement(node, first, "at").map((line) => `    ${line}`),
            "    sum += product ? h * normalized : h;",
            "}"
        ],
        "value": "sum",
        "output": "scratch0"
    });
    return { "passes": [sums, normalizeGradElements(node, target, scratchInput(2 * groups.groups))], "scratch": [{ "count": 2 * groups.groups }] };
}

/**
 * normalizeGrad's last draw: each element from the sums of h and of h * y of its group, two
 * values a group in the texture `sums` (a pass's input: [name, { count, dtype }]).
 */
export function normalizeGradElements(node, target, sums) {
    const [x] = node.inputs;
    const all = inputsOf(node).map((input, index) => [index, input]);
    const glsl = new Glsl(target);
    const layout = groupLayout(glsl, x.shape, node.attrs.axes);
    return pass(glsl, {
        "inputs": [...all, sums],
        "count": sizeOf(x.shape),
        "body": [`${glsl.index} g = ${layout.groupOf("i")};`, ...gradientElement(node, glsl, "i")],
        "value": `reciprocal * (h - input5_at(${glsl.code`g * ${2}`}) / ${layout.size}.0 - normalized * input5_at(${glsl.code`g * ${2} + ${1}`}) / ${layout.size}.0)`,
        "output": "result"
    });
}
