// GPU cases: fixed bugs of the shaders of the math ops at the limits of float32, each kept by a
// case: NaN, the infinities and -0 where the host has them, and the remainder of floats near whole
// quotients, pow of subnormal numbers, the variance of no elements, divisions by the largest
// numbers, pow of powers of two, NaN rounded to a narrow float on "webgl", pow to negative whole
// powers, quantize by huge scales, argSort's order of subnormal numbers beside ±0, and NaN rounded
// to bfloat16. They run on the backend of the devices they are given (`devices.backend`, default
// gpuBackend's: "webgpu", or "vulkan" and "cuda", which run them too), so that the WebGL cases run them too; "webgl" promises neither NaN and infinities
// nor -0 (docs/architecture/webgl.md), and skips the cases of those. The conformance sweep
// (conformance.js) found them all but the last.

import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { Random } from "../../../src/core/random.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { caseList, check, compare, gpuBackend, newGraph } from "./checks.js";

export const { cases, add } = caseList();

const backendOf = (devices) => devices.backend ?? gpuBackend.name;

// A case's skip where the backend does not promise NaN, the infinities and -0, or null.
const unpromised = (devices) => (backendOf(devices) === "webgl" ? { "skipped": "\"webgl\" promises neither NaN and infinities nor -0" } : null);

// exp(NaN) was Infinity, log(0) -88 and log of a negative number 0, pow(1, ±Infinity) Infinity
// (Math.pow's is NaN), and sigmoid(NaN) a number; WGSL and GLSL may assume that no value is NaN
// or infinite, and the shaders now look at the bits for them.
add("exp, log, log1p, pow and sigmoid give NaN and the infinities where the host does", async (devices) => {
    const skip = unpromised(devices);
    if (skip) {
        return skip;
    }
    const x = [NaN, -0, 0, Infinity, -Infinity, 1, -1, 2.5, -3];
    const { graph, ops } = newGraph();
    const a = ops.input("x", [BATCH, x.length]);
    const b = ops.input("y", [BATCH, x.length]);
    const fetches = [ops.exp(a), ops.log(a), ops.log1p(a), ops.pow(a, b), ops.sigmoid(a)];
    const y = [...x.map(() => Infinity), ...x.map(() => -Infinity), ...x];
    await compare(devices.device, graph, { fetches }, { "x": [[...x, ...x, ...x], [3, x.length]], "y": [y, [3, x.length]] }, { "backend": backendOf(devices) });
    return null;
});

// relu(-0) was 0, and relu(NaN) 0, where drivers made max(x, 0.0) of the shader's
// `x < 0.0 ? 0.0 : x` (Mesa's, in Firefox, and WebKit's); and so after a product's bias, where the
// rewrite fuses the activation into dense.
add("relu keeps -0 and NaN, alone and after the bias of a dense product", async (devices) => {
    const skip = unpromised(devices);
    if (skip) {
        return skip;
    }
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const kernel = ops.input("kernel", [4, 3]);
    const bias = ops.input("bias", [3]);
    const fetches = [ops.relu(x), ops.relu(ops.add(ops.matmul(x, kernel), bias))];
    const feeds = {
        "x": [[-0, NaN, -1, 2, 3, -4, 0, 1, -0, -0, 5, -5], [3, 4]],
        "kernel": [[1, -1, 2, 0, 3, 1, -2, 1, 0, 1, 1, -1], [4, 3]],
        "bias": [[NaN, -100, -0], [3]]
    };
    await compare(devices.device, graph, { fetches }, feeds, { "backend": backendOf(devices), "exact": true });
    return null;
});

// softmax, logSoftmax and logSumExp of a row that held NaN were numbers: the exp of their shaders
// made Infinity of NaN.
add("softmax, logSoftmax and logSumExp of a row that holds NaN are NaN", async (devices) => {
    const skip = unpromised(devices);
    if (skip) {
        return skip;
    }
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 4]);
    const fetches = [ops.softmax(x), ops.logSoftmax(x), ops.logSumExp(x, [1])];
    await compare(devices.device, graph, { fetches }, { "x": [[1, NaN, 2, 3, 1, 2, 3, 4, -Infinity, 0, 1, 2], [3, 4]] }, { "backend": backendOf(devices) });
    return null;
});

// The floored remainder of floats was a whole divisor off near whole quotients: a / b rounds to
// a whole number (0.3 / 0.1 to 3 in float32), and a - b * floor(a / b) fell below 0. Now it is
// exact, on every backend.
add("the remainder of floats is exact near whole quotients", async (devices) => {
    const a = [0.3, -0.3, 0.7, 1, 0.6, -0.6, 3.3, 33554430, 1e30, 7, -7, 0.5];
    const b = [0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 1.1, 3, 7, -0.7, 0.7, -0.1];
    const { graph, ops } = newGraph();
    const fetches = [ops.mod(ops.input("a", [BATCH, a.length]), ops.input("b", [BATCH, b.length]))];
    await compare(devices.device, graph, { fetches }, { "a": [a, [1, a.length]], "b": [b, [1, b.length]] }, { "backend": backendOf(devices), "exact": true });
    return null;
});

// pow of a subnormal x was exp2(y log2 x) with the GPU's log2, which llvmpipe's takes a
// subnormal's exponent for the smallest normal one's: pow(1e-40, -0.5) was 1.3e19, not 1e20. Now
// the value is the host's, or the host's of 0 where the GPU takes the subnormal number for 0
// (WGSL and GLSL allow it).
add("pow of a subnormal number is the host's, or the host's of 0", async (devices) => {
    const skip = unpromised(devices);
    if (skip) {
        return skip;
    }
    const x = [1e-40, 9.18e-41, 1e-39, 1e-45, 1.1e-38].map(Math.fround);
    const y = [-0.5, 0.5, -0.25, 0.75, -1.5];
    const { graph, ops } = newGraph();
    const fetches = [ops.pow(ops.input("x", [BATCH, 1]), ops.input("y", [y.length]))];
    const executable = new Executable(graph, { fetches }, { "backend": backendOf(devices), "device": devices.device, "smallOnHost": false });
    const variables = new DeviceVariableStore(graph, devices.device);
    try {
        const feeds = { "x": new Tensor(x, [x.length, 1]), "y": new Tensor(y, [y.length]) };
        const [result] = await executable.run({ feeds, variables });
        const values = Array.from(result[VALUES]);
        [result, feeds.x, feeds.y].forEach((tensor) => tensor.dispose());
        values.forEach((value, i) => {
            const [a, b] = [x[Math.floor(i / y.length)], y[i % y.length]];
            const near = (expected) => value === expected || (Number.isFinite(expected) && Math.abs(value - expected) <= 1e-4 * Math.abs(expected));
            check(near(Math.fround(a ** b)) || near(0 ** b), `pow(${a}, ${b}) is ${value}, not ${Math.fround(a ** b)} (or ${0 ** b})`);
        });
    } finally {
        executable.dispose();
        variables.dispose();
    }
    return null;
});

// The variance of no elements was 0 on llvmpipe, whose division makes 0 of 0 / 0: it is NaN, as
// on the host, written as such. Both cases keep their small work on the device.
add("the variance of no elements is NaN", async (devices) => {
    const skip = unpromised(devices);
    if (skip) {
        return skip;
    }
    const { graph, ops } = newGraph();
    const x = ops.input("x", [0, 4]);
    await compare(devices.device, graph, { "fetches": [ops.variance(x, [0]), ops.variance(x, [0, 1], true)] }, { "x": [[], [0, 4]] }, { "backend": backendOf(devices), "smallOnHost": false });
    return null;
});

// A division by a number from 2^126 on was 0, or NaN for Infinity, on D3D12 and ANGLE's Direct3D
// 11: they divide as a * (1 / b), whose 1 / b is subnormal and taken for 0. So was softsign of the
// largest numbers, x / (|x| + 1). The shaders scale both by 1/4 there first.
add("a division by the largest numbers, and softsign of them, are the host's", async (devices) => {
    const largest = 3.4028234663852886e38;
    const a = [largest, -largest, Math.fround(largest * 0.996), 3, 1, 7, ...(unpromised(devices) ? [] : [Infinity, -Infinity])];
    const b = [largest, largest, largest, 2 ** 127, 2 ** 126, -(2 ** 126), ...(unpromised(devices) ? [] : [largest, largest])];
    const { graph, ops } = newGraph();
    const x = ops.input("a", [BATCH, a.length]);
    const fetches = [ops.div(x, ops.input("b", [BATCH, b.length])), ops.softsign(x)];
    await compare(devices.device, graph, { fetches }, { "a": [a, [1, a.length]], "b": [b, [1, b.length]] }, { "backend": backendOf(devices) });
    return null;
});

// pow(0.5, -100) was 2^100 to within 1e-5 and pow(0.5, -128) finite on D3D12, from exp2(y log2|x|)
// with the GPU's log2 and exp2. Now log2|x| is its exponent and the series of its mantissa, and
// the power of two of the whole part of y log2|x| is made exactly: a power of two to a whole power
// is exact.
add("pow of a power of two to a large whole power is exact, and overflows to Infinity", async (devices) => {
    const x = [0.5, 2, 0.25, 4, 0.5, -2, 8, ...(unpromised(devices) ? [] : [0.5, 2])];
    const y = [-100, 100, -60, 50, -127, 101, -40, ...(unpromised(devices) ? [] : [-128, 200])];
    const { graph, ops } = newGraph();
    const fetches = [ops.pow(ops.input("x", [BATCH, x.length]), ops.input("y", [BATCH, y.length]))];
    await compare(devices.device, graph, { fetches }, { "x": [x, [1, x.length]], "y": [y, [1, y.length]] }, { "backend": backendOf(devices), "exact": true });
    return null;
});

// On "webgl", NaN that mod and pow make (mod by 0, pow of a negative number to a fraction) was
// the largest value of a narrow float without NaN, where the host's is 0: ANGLE's Direct3D 11
// folded the shaders' 0.0 / 0.0, and took the NaN of a function's result for a number in x != x.
// NaN is now made while the shader runs, and seen through a 0 the compiler cannot know.
add("NaN that mod and pow make rounds to a narrow float as on the host", async (devices) => {
    const a = [0, 1.5, -1, -2, 3];
    const b = [0, 0, 0.5, 1.5, 0];
    const { graph, ops } = newGraph();
    const x = ops.input("a", [BATCH, a.length], "fp4_e2m1");
    const y = ops.input("b", [BATCH, b.length], "fp4_e2m1");
    const fetches = [ops.mod(x, y), ops.pow(x, y)];
    const feeds = { "a": [a, [1, a.length], "fp4_e2m1"], "b": [b, [1, b.length], "fp4_e2m1"] };
    await compare(devices.device, graph, { fetches }, feeds, { "backend": backendOf(devices), "exact": true });
    return null;
});

// pow of x below 1 to a negative whole power took the reciprocal of x^|y|, which below the normal
// numbers a GPU flushes to 0 (Direct3D by its rules; SwiftShader too): pow(0.0583, -31) was
// Infinity, not 1.84e38. And quantize divided as the GPU does, a * (1 / b), which a scale of 2^126
// or more made 0: quantize(3e38, 1e38) was 0, not 3. Found by the WebGL review (2026-12-15), on
// "webgl2", "webgl" and "webgpu" alike.
add("pow of a small number to a negative whole power is finite where the host's is, and quantize by a huge scale", async (devices) => {
    const { graph, ops } = newGraph();
    const x = [0.0583, 0.06, 0.013, 0.0125, 0.5, -0.07, 3, 1e-5].map(Math.fround);
    const y = [-31, -20, -32, -1];
    const fetches = [ops.pow(ops.input("x", [x.length, 1]), ops.input("y", [y.length]))];
    await compare(devices.device, graph, { fetches }, { "x": [x, [x.length, 1]], "y": [y, [y.length]] }, { "backend": backendOf(devices), "smallOnHost": false, "tolerance": 1e-5 });
    const scaled = newGraph();
    const quantized = [scaled.ops.quantize(scaled.ops.input("x", [4]), scaled.ops.input("scale", []), "int8")];
    await compare(devices.device, scaled.graph, { "fetches": quantized }, { "x": [[3e38, -2e38, 1e38, 5e37], [4]], "scale": [[1e38], []] }, { "backend": backendOf(devices), "smallOnHost": false, "exact": true });
    return null;
});

// argSort compared floats with <, which a GPU may answer for a subnormal number as for 0 in one
// comparison and not in the next: on SwiftShader the sweep's sort of float32 put -0 where 0
// belonged, beside 1e-40, once. Now the shaders compare the values' bits, one order throughout:
// each row's is the host's, or the host's of the row with its subnormal numbers as 0 (where the
// GPU reads them so), never a mix. Rows in a workgroup's memory and longer ones, in passes.
add("argSort orders subnormal numbers beside ±0 one way throughout: the host's order, or the host's of them as 0", async (devices) => {
    const skip = unpromised(devices);
    if (skip) {
        return skip;
    }
    const random = new Random(31, "subnormal sort");
    const tiny = [0, 2 ** -133, 3 * 2 ** -133, 2 ** -127, 2 ** -126, 2 ** -100, 1];
    const sets = [["float32", 2 ** -126, tiny], ["bfloat16", 2 ** -126, tiny]];
    if (devices.device.target.float64 === true) {
        sets.push(["float64", 2 ** -1022, [0, 5e-324, 1e-310, 2 ** -1022, 1e-300, 1]]);
    }
    for (const [dtype, smallest, magnitudes] of sets) {
        const values = magnitudes.flatMap((value) => [value, -value]);
        for (const [rows, length, descending] of [[24, 37, false], [2, 9000, true]]) {
            const x = Array.from({ "length": rows * length }, () => values[random.below(values.length)]);
            const { graph, ops } = newGraph();
            const fetches = [ops.argSort(ops.input("x", [BATCH, length], dtype), 1, descending)];
            const executable = new Executable(graph, { fetches }, { "backend": backendOf(devices), "device": devices.device, "smallOnHost": false });
            const variables = new DeviceVariableStore(graph, devices.device);
            try {
                const feed = new Tensor(x, [rows, length], { dtype });
                const [result] = await executable.run({ "feeds": { "x": feed }, variables });
                const positions = Array.from(result[VALUES]);
                [result, feed].forEach((tensor) => tensor.dispose());
                for (let r = 0; r < rows; r++) {
                    const row = x.slice(r * length, (r + 1) * length);
                    const sorted = (keys) => [...keys.keys()].sort((p, q) => (descending ? keys[q] - keys[p] : keys[p] - keys[q])).join();
                    const got = positions.slice(r * length, (r + 1) * length).join();
                    const asZero = sorted(row.map((value) => (Math.abs(value) < smallest ? 0 : value)));
                    check(got === sorted(row) || got === asZero, `row ${r} of ${rows} x ${length} ${dtype}: neither the host's order nor that of its subnormal numbers as 0`);
                }
            } finally {
                executable.dispose();
                variables.dispose();
            }
        }
    }
    return null;
});

// A NaN rounded to bfloat16 whose payload was in the low half of its bits alone was an infinity on
// "vulkan" and "cuda", which store the top half: the rounding (webgpu/wgsl/rounding.js) kept the
// NaN as it was, and now makes it quiet, its top mantissa bit set. Found by a case of precision.js.
add("a NaN whose payload is in the low half of its bits rounds to bfloat16's NaN", async (devices) => {
    const x = new Float32Array(Uint32Array.of(0x7f800001, 0xff800001, 0x7f80ffff, 0xff800100, 0x7fc00000, 0x7f800000, 0x3f808000, 0).buffer);
    const { graph, ops } = newGraph();
    const fetches = [ops.cast(ops.input("x", [x.length]), "bfloat16")];
    return unpromised(devices) ?? compare(devices.device, graph, { fetches }, { "x": [x, [x.length]] }, { "backend": backendOf(devices), "smallOnHost": false, "exact": true }).then(() => null);
});
