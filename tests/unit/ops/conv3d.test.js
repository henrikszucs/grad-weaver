// The convolutions of volumes (src/ops/definitions/composite/conv3d.js), which are their
// decompositions into the 2-D ops, one per depth tap: their values against direct loops over the
// taps, with NaN and infinities where skipped taps and padding must not take them; the rounding of
// each depth tap's sum before the next is added, which is what conv3d computes; the transpose and
// the kernel gradient as conv3d's adjoints. Their rules are in graph.test.js, their gradients in
// autodiff.test.js, and their compiled steps in compiler-kernels.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Random } from "../../../src/core/random.js";
import { assertClose, assertSameValues, evaluate, newGraph } from "../../helpers/helpers.js";

async function compute(inputs, build) {
    const { graph, ops } = newGraph();
    const feeds = {};
    const symbols = inputs.map(([values, shape, dtype], index) => {
        feeds[`input${index}`] = [values, shape, dtype];
        return ops.input(`input${index}`, shape, dtype);
    });
    const [result] = await evaluate(graph, [build(ops, ...symbols)], { feeds });
    return result;
}

const size = (shape) => shape.reduce((a, b) => a * b, 1);
const offsetOf = (shape, index) => index.reduce((offset, position, axis) => offset * shape[axis] + position, 0);

/**
 * Every term of a 3-D convolution of a volume of `xShape` with a kernel of `kernelShape`, as
 * (index into the result, into x, into the kernel), the taps outside the volume left out: the
 * three ops are sums of these, each in its own place.
 */
function terms(xShape, kernelShape, { strides, dilations, groups, pads }) {
    const [batch, ...sizes] = xShape.slice(0, 4);
    const channels = xShape[4];
    const [groupChannels, outChannels] = kernelShape.slice(3);
    const outSizes = sizes.map((extent, axis) => Math.floor((extent + pads[2 * axis] + pads[2 * axis + 1] - (kernelShape[axis] - 1) * dilations[axis] - 1) / strides[axis]) + 1);
    const resultShape = [batch, ...outSizes, outChannels];
    const list = [];
    for (let b = 0; b < batch; b++) {
        for (let result = 0; result < size(outSizes); result++) {
            const out = [Math.floor(result / (outSizes[1] * outSizes[2])), Math.floor(result / outSizes[2]) % outSizes[1], result % outSizes[2]];
            for (let tap = 0; tap < size(kernelShape.slice(0, 3)); tap++) {
                const taps = [Math.floor(tap / (kernelShape[1] * kernelShape[2])), Math.floor(tap / kernelShape[2]) % kernelShape[1], tap % kernelShape[2]];
                const at = out.map((position, axis) => position * strides[axis] + taps[axis] * dilations[axis] - pads[2 * axis]);
                if (at.some((position, axis) => position < 0 || position >= sizes[axis])) {
                    continue;
                }
                for (let o = 0; o < outChannels; o++) {
                    const group = Math.floor(o / (outChannels / groups));
                    for (let c = 0; c < groupChannels; c++) {
                        list.push([offsetOf(resultShape, [b, ...out, o]), offsetOf(xShape, [b, ...at, group * groupChannels + c]), offsetOf(kernelShape, [...taps, c, o])]);
                    }
                }
            }
        }
    }
    return { resultShape, "terms": list, channels };
}

// The three ops as direct sums of the terms, in float64.
function direct(xShape, kernelShape, settings, x, kernel, gradient) {
    const { resultShape, "terms": list } = terms(xShape, kernelShape, settings);
    const convolved = new Float64Array(size(resultShape));
    const transposed = new Float64Array(size(xShape));
    const kernelGradient = new Float64Array(size(kernelShape));
    for (const [result, at, tap] of list) {
        convolved[result] += x[at] * kernel[tap];
        transposed[at] += gradient[result] * kernel[tap];
        kernelGradient[tap] += x[at] * gradient[result];
    }
    return { resultShape, "convolved": Array.from(convolved), "transposed": Array.from(transposed), "kernelGradient": Array.from(kernelGradient) };
}

// [depth, height, width, kernel's depth, height and width, in and out channels, settings].
const CASES = [
    [3, 4, 4, 2, 2, 2, 2, 3, { "strides": [1, 1, 1], "dilations": [1, 1, 1], "groups": 1, "pads": [0, 0, 0, 0, 0, 0] }],
    [5, 3, 4, 3, 2, 2, 2, 2, { "strides": [2, 1, 2], "dilations": [1, 1, 1], "groups": 1, "pads": [1, 1, 0, 1, 1, 0] }],
    [6, 3, 3, 2, 1, 2, 4, 6, { "strides": [1, 1, 1], "dilations": [3, 1, 2], "groups": 2, "pads": [2, 0, 0, 0, 1, 1] }],
    // The first result depth reads only padding; strides skip depths; depthwise.
    [5, 3, 3, 3, 2, 1, 3, 3, { "strides": [3, 2, 1], "dilations": [1, 1, 1], "groups": 3, "pads": [3, 3, 1, 0, 0, 0] }]
];

const settingsOf = ({ strides, dilations, groups, pads }) => [strides, "valid", dilations, groups, pads];

test("conv3d, its transpose and its kernel gradient: the sums of their terms, NaN and infinities only where a tap reads them", async () => {
    const random = new Random(26, "conv3d values");
    // Small whole numbers, whose sums are exact in any order, so that the ops must give exactly
    // the direct loops' values; NaN and infinities among them, in the volumes and the kernels.
    const numbers = (count) => Array.from({ "length": count }, () => {
        const pick = random.below(40);
        return pick === 0 ? NaN : pick === 1 ? Infinity : pick === 2 ? -Infinity : random.below(9) - 4;
    });
    for (const [depth, height, width, kernelDepth, kernelHeight, kernelWidth, inChannels, outChannels, settings] of CASES) {
        for (const dtype of ["float32", "float64"]) {
            const xShape = [2, depth, height, width, inChannels];
            const kernelShape = [kernelDepth, kernelHeight, kernelWidth, inChannels / settings.groups, outChannels];
            const x = numbers(size(xShape));
            const kernel = numbers(size(kernelShape));
            const { resultShape } = terms(xShape, kernelShape, settings);
            const gradient = numbers(size(resultShape));
            const expected = direct(xShape, kernelShape, settings, x, kernel, gradient);
            const name = `${xShape} * ${kernelShape}, ${JSON.stringify(settings)}, ${dtype}`;
            const convolved = await compute([[x, xShape, dtype], [kernel, kernelShape, dtype]], (ops, v, k) => ops.conv3d(v, k, ...settingsOf(settings)));
            assert.deepEqual(convolved.shape, resultShape, name);
            assertSameValues(convolved.values, expected.convolved, `conv3d, ${name}`);
            const transposed = await compute([[gradient, resultShape, dtype], [kernel, kernelShape, dtype]], (ops, g, k) => ops.conv3dTranspose(g, k, [depth, height, width], ...settingsOf(settings)));
            assertSameValues(transposed.values, expected.transposed, `conv3dTranspose, ${name}`);
            const kernelGradient = await compute([[x, xShape, dtype], [gradient, resultShape, dtype]], (ops, v, g) => ops.conv3dKernelGradient(v, g, [kernelDepth, kernelHeight, kernelWidth], ...settingsOf(settings)));
            assertSameValues(kernelGradient.values, expected.kernelGradient, `conv3dKernelGradient, ${name}`);
        }
    }
});

test("conv3d rounds each depth tap's sum to the dtype before adding the next", async () => {
    const random = new Random(27, "conv3d rounding");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const [depth, height, width, kernelDepth, kernelHeight, kernelWidth, inChannels, outChannels, settings] = CASES[2];
    const xShape = [2, depth, height, width, inChannels];
    const kernelShape = [kernelDepth, kernelHeight, kernelWidth, inChannels / settings.groups, outChannels];
    const x = numbers(size(xShape)).map(Math.fround);
    const kernel = numbers(size(kernelShape)).map(Math.fround);
    // Each tap's sum in float64, its terms in conv2d's order (kernel row, column, then channel),
    // rounded to float32; then the taps added in order, each sum rounded.
    const { resultShape, "terms": list } = terms(xShape, kernelShape, settings);
    const tapSums = new Map();
    for (const [result, at, tap] of list) {
        const key = `${result},${Math.floor(tap / size(kernelShape.slice(1)))}`;
        tapSums.set(key, (tapSums.get(key) ?? 0) + x[at] * kernel[tap]);
    }
    const expected = Array.from({ "length": size(resultShape) }, (_, result) => {
        let total = 0;
        for (let d = 0; d < kernelDepth; d++) {
            const sum = tapSums.get(`${result},${d}`);
            if (sum !== undefined) {
                total = Math.fround(total + Math.fround(sum));
            }
        }
        return total;
    });
    const actual = await compute([[x, xShape], [kernel, kernelShape]], (ops, v, k) => ops.conv3d(v, k, ...settingsOf(settings)));
    assertSameValues(actual.values, expected);
    // In float64 it is the sum of the terms, within float64's precision.
    const precise = await compute([[x, xShape, "float64"], [kernel, kernelShape, "float64"]], (ops, v, k) => ops.conv3d(v, k, ...settingsOf(settings)));
    assertClose(precise.values, direct(xShape, kernelShape, settings, x, kernel, new Array(size(resultShape)).fill(0)).convolved, 1e-12);
});

test("conv3d of int32 wraps as each tap's sum is added", async () => {
    // Two depth taps that give 2^30 each: their sum wraps to -2^31.
    const wrapped = await compute([[[2 ** 30, 2 ** 30], [1, 2, 1, 1, 1], "int32"], [[1, 1], [2, 1, 1, 1, 1], "int32"]], (ops, x, k) => ops.conv3d(x, k));
    assert.deepEqual(wrapped, { "shape": [1, 1, 1, 1, 1], "dtype": "int32", "values": [-(2 ** 31)] });
});

test("conv3dTranspose and conv3dKernelGradient are conv3d's adjoints, with \"same\" padding too", async () => {
    const random = new Random(28, "conv3d adjoints");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
    for (const [strides, dilations, groups] of [[[1, 1, 1], [1, 1, 1], 1], [[2, 2, 1], [1, 2, 1], 2], [[3, 1, 2], [2, 1, 1], 4]]) {
        const settings = [strides, "same", dilations, groups, null];
        const xShape = [2, 5, 4, 5, 4];
        const kernelShape = [3, 2, 3, 4 / groups, 4];
        const x = [numbers(size(xShape)), xShape, "float64"];
        const kernel = [numbers(size(kernelShape)), kernelShape, "float64"];
        const y = await compute([x, kernel], (ops, v, k) => ops.conv3d(v, k, ...settings));
        const g = [numbers(y.values.length), y.shape, "float64"];
        const back = await compute([g, kernel], (ops, gradient, k) => ops.conv3dTranspose(gradient, k, xShape.slice(1, 4), ...settings));
        const kernelGradient = await compute([x, g], (ops, v, gradient) => ops.conv3dKernelGradient(v, gradient, kernelShape.slice(0, 3), ...settings));
        const expected = dot(y.values, g[0]);
        assertClose([dot(x[0], back.values), dot(kernel[0], kernelGradient.values)], [expected, expected], 1e-12);
    }
});
