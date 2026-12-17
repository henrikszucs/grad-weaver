// The page of browser-large-kernels.mjs: single kernels on a WebGL device at the shapes of the
// large networks (large-networks.mjs), from the sources (src/), timed as large-kernels.mjs times
// WebGPU's: operands are variables kept on the device, of values from a seed, and only the sum of
// the result's first 16 elements is read back; a step that reads a small sum is timed too, and
// taken off by the runner. Each case gets a device of its own, so that one that loses its context
// (a draw longer than the system allows) ends only itself. It sets window.largeKernelCases and
// window.timeLargeKernel(name, backend, { runs, kernels }), which resolves to { mean, least,
// kernels } in milliseconds, or { failed }, or { skipped }.

import { webgl, webgl2 } from "../../../src/backend/webgl/index.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { sizeOf } from "../../../src/core/graph/shape.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";

const VOCABULARY = 50257;
const WIDTH = 768;

// Each case: its name, and the value it computes from variables made by `v(name, shape, dtype,
// below)`: floats between -1 and 1, or whole numbers below `below`.
const scatter = (positions) => (ops, v) => ops.scatterAdd(v("indices", [positions], "int32", VOCABULARY), v("values", [positions, WIDTH]), VOCABULARY);
const CASES = [
    // A step's own cost: what the runner takes off every case.
    ["overhead", (ops, v) => v("x", [16, 16])],
    // GPT-2's embedding and its gradient: 1,024 tokens (a batch of 1) and 4,096 (of 4).
    ["gather 1024 rows of [50257, 768]", (ops, v) => ops.gather(v("table", [VOCABULARY, WIDTH]), v("indices", [1024], "int32", VOCABULARY))],
    ["scatterAdd 1024 x 768 into 50257", scatter(1024)],
    ["scatterAdd 4096 x 768 into 50257", scatter(4096)],
    // The gradient of a pad, flip or roll, as large-kernels.mjs has them.
    ["indexAdd [64, 34, 32, 64] into 32 rows", (ops, v) => ops.indexAdd(v("values", [64, 34, 32, 64]), v("indices", [34], "int32", 32), 1, 32)],
    ["indexAdd [4, 4096, 768] into 4096 steps", (ops, v) => ops.indexAdd(v("values", [4, 4096, 768]), v("indices", [4096], "int32", 4096), 1, 4096)],
    ["indexAdd [4, 514, 512, 64] into 512 rows", (ops, v) => ops.indexAdd(v("values", [4, 514, 512, 64]), v("indices", [514], "int32", 512), 1, 512)],
    // Softmax of GPT-2's attention (12 heads of 1,024), Stable Diffusion's largest attention (8
    // heads of 4,096) for one sample, a token's scores, and the scores of a step of GPT-2.
    ["softmax [1, 12, 1024, 1024]", (ops, v) => ops.softmax(v("x", [1, 12, 1024, 1024]), 3)],
    ["softmax [1, 8, 4096, 4096]", (ops, v) => ops.softmax(v("x", [1, 8, 4096, 4096]), 3)],
    ["softmax [1, 50257]", (ops, v) => ops.softmax(v("x", [1, VOCABULARY]), 1)],
    ["logSoftmax [1024, 50257]", (ops, v) => ops.logSoftmax(v("x", [1024, VOCABULARY]), 1)],
    ["logSoftmax [4096, 50257]", (ops, v) => ops.logSoftmax(v("x", [4096, VOCABULARY]), 1)],
    // Long rows: a running sum, whose work grows with the square of a row's length on WebGL, and
    // the reductions and argMax of a token's scores.
    ["cumulativeSum [4096, 1024]", (ops, v) => ops.cumulativeSum(v("x", [4096, 1024]), 1)],
    ["cumulativeSum [256, 4096]", (ops, v) => ops.cumulativeSum(v("x", [256, 4096]), 1)],
    ["cumulativeSum [16, 65536]", (ops, v) => ops.cumulativeSum(v("x", [16, 65536]), 1)],
    ["reduceMax [4096, 50257]", (ops, v) => ops.reduceMax(v("x", [4096, VOCABULARY]), [1])],
    ["argMax [4096, 50257]", (ops, v) => ops.cast(ops.argMax(v("x", [4096, VOCABULARY]), 1), "float32")],
    ["layer normalization [4096, 768]", (ops, v) => ops.normalize(v("x", [4096, WIDTH]), v("scale", [WIDTH]), v("bias", [WIDTH]), [-1], 1e-5)]
];

// Values from a seed (a linear congruential generator: the values only have to differ).
function valuesOf(shape, dtype, below) {
    const data = dtype === "int32" ? new Int32Array(sizeOf(shape)) : new Float32Array(sizeOf(shape));
    let state = 12345;
    for (let index = 0; index < data.length; index++) {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        data[index] = dtype === "int32" ? state % below : state / 2 ** 31 - 1;
    }
    return data;
}

window.largeKernelCases = CASES.map(([name]) => name);

window.timeLargeKernel = async (name, backend, { runs, kernels = {} }) => {
    const module = { webgl, webgl2 }[backend];
    if (!(await module.isAvailable())) {
        return { "skipped": `"${backend}" is not available in this browser` };
    }
    const build = CASES.find(([each]) => each === name)[1];
    let device = null;
    let store = null;
    let executable = null;
    try {
        device = await module.createDevice({ "resource": "bench-large-kernels" });
        const graph = new Graph();
        const ops = createBuilder(graph);
        const made = [];
        const variable = (label, shape, dtype = "float32", below = 0) => {
            made.push([label, shape, dtype, below]);
            return ops.read(graph.addVariable(label, shape, { dtype, "trainable": false }));
        };
        const value = build(ops, variable);
        const step = { "fetches": [ops.reduceSum(ops.slice(ops.reshape(value, [sizeOf(value.shape)]), 0, 0, 16))] };
        store = new DeviceVariableStore(graph, device);
        made.forEach(([label, shape, dtype, below]) => store.place(label, valuesOf(shape, dtype, below)));
        executable = new Executable(graph, step, { backend, device, kernels });
        const once = async () => (await executable.run({ "feeds": {}, "variables": store })).forEach((tensor) => tensor.dispose());
        const start = performance.now();
        await once();
        const first = performance.now() - start;
        // Lets the GPU reach its clocks.
        for (let index = 0; index < 2; index++) {
            await once();
        }
        const times = [];
        for (let index = 0; index < runs; index++) {
            const begun = performance.now();
            await once();
            times.push(performance.now() - begun);
        }
        times.sort((a, b) => a - b);
        const used = executable.plan().nodes.map((node) => node.kernel).filter((kernel) => kernel && !/reduceSum|slice|reshape/.test(kernel));
        return { first, "mean": times.reduce((sum, ms) => sum + ms, 0) / runs, "least": times[0], "kernels": used };
    } catch (error) {
        return { "failed": `${error.name}: ${String(error.message).slice(0, 600)}` };
    } finally {
        executable?.dispose();
        store?.dispose();
        device?.destroy();
    }
};
