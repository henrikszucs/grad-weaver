// GPU cases: fixed bugs of the shaders of the math ops at the limits of float32, each kept by a
// case: NaN, the infinities and -0 where the host has them, and the remainder of floats near whole
// quotients, pow of subnormal numbers, the variance of no elements. They run on the backend of the devices they are given (`devices.backend`, default
// "webgpu"), so that the WebGL cases run them too; "webgl" promises neither NaN and infinities
// nor -0 (docs/architecture/webgl.md), and skips the cases of those. The conformance sweep
// (conformance.js) found them all.

import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { caseList, check, compare, newGraph } from "./checks.js";

export const { cases, add } = caseList();

const backendOf = (devices) => devices.backend ?? "webgpu";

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
