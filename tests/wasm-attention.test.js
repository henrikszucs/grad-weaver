// The "wasm" backend's attention and its gradient (src/backend/wasm/kernels/attention.js): a head's
// products in WebAssembly, its softmax in JavaScript, bit for bit the interpreter's results (and
// so the "js" kernels'), in float32 and float64, causal or not, with masks of every shape that
// broadcasts to the scores, a query of another length than the key's, keys and values of other
// sizes, NaN and infinities among the values, on one thread and on three.

import assert from "node:assert/strict";
import { test } from "node:test";
import wasm from "../src/backend/wasm/index.js";
import { Random } from "../src/core/random.js";
import { Executable } from "../src/core/runtime/executable/index.js";
import { run } from "../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../src/core/tensor.js";
import { assertSameValues, newGraph } from "./helpers.js";

const random = new Random(23, "wasm-attention");
const sizeOf = (shape) => shape.reduce((product, size) => product * size, 1);
const numbers = (count) => Array.from({ "length": count }, (_, index) => (index === 3 ? NaN : index === 7 ? Infinity : random.normal()));

// attention and attentionGrad of one form, compared with the interpreter; returns their kernels.
function compare(device, { dtype, batch, steps, positions, heads, keyDim, valueDim, causal, mask }) {
    const { graph, ops } = newGraph();
    const query = ops.input("query", [batch, steps, heads, keyDim], dtype);
    const key = ops.input("key", [batch, positions, heads, keyDim], dtype);
    const value = ops.input("value", [batch, positions, heads, valueDim], dtype);
    const allowed = mask === null ? null : ops.input("mask", mask, "bool");
    const output = ops.attention(query, key, value, allowed, causal);
    const gradient = ops.input("gradient", [batch, steps, heads, valueDim], dtype);
    const grads = ops.attentionGrad(query, key, value, allowed ?? ops.constant(1, [], "bool"), output, gradient, causal);
    const feeds = {
        "query": new Tensor(numbers(batch * steps * heads * keyDim), [batch, steps, heads, keyDim], { dtype }),
        "key": new Tensor(numbers(batch * positions * heads * keyDim), [batch, positions, heads, keyDim], { dtype }),
        "value": new Tensor(numbers(batch * positions * heads * valueDim), [batch, positions, heads, valueDim], { dtype }),
        "gradient": new Tensor(numbers(batch * steps * heads * valueDim), [batch, steps, heads, valueDim], { dtype })
    };
    if (mask !== null) {
        // Some steps see nothing, which weighs every position alike.
        feeds.mask = new Tensor(Array.from({ "length": sizeOf(mask) }, (_, index) => (index % 4 === 1 || index < 2 ? 0 : 1)), mask, { "dtype": "bool" });
    }
    const fetches = [output, grads];
    const expected = run(graph, { feeds, fetches });
    const executable = new Executable(graph, { fetches }, { "backend": "wasm", device });
    const actual = executable.run({ feeds });
    expected.forEach((tensor, index) => assertSameValues(actual[index][VALUES], tensor[VALUES], `${dtype}, causal ${causal}, mask ${mask}, fetch ${index}`));
    const kernels = executable.plan().nodes.filter((node) => node.op.startsWith("attention")).map((node) => node.kernel);
    [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    executable.dispose();
    return kernels;
}

for (const threads of [1, 3]) {
    test(`attention and its gradient on ${threads} thread${threads === 1 ? "" : "s"}: every form, bit for bit`, async () => {
        const device = await wasm.createDevice({ "resource": `wasm-attention-${threads}`, "options": { threads } });
        const batch = 3;
        for (const dtype of ["float32", "float64"]) {
            for (const causal of [false, true]) {
                // Self-attention, cross-attention (a query of another length), keys and values of other sizes.
                for (const [steps, positions, heads, keyDim, valueDim] of [[13, 13, 2, 8, 8], [5, 11, 3, 4, 6], [9, 2, 1, 16, 3]]) {
                    for (const mask of [null, [positions], [steps, positions], [batch, 1, 1, positions], [batch, 1, steps, positions], [batch, heads, steps, positions]]) {
                        const kernels = compare(device, { dtype, batch, steps, positions, heads, keyDim, valueDim, causal, mask });
                        assert.deepEqual(kernels, ["wasm.attention.heads", "wasm.attentionGrad.heads"]);
                    }
                }
            }
        }
        device.destroy();
    });
}

test("attention on several threads: each thread its own scratch memory, the workers computing heads", async () => {
    const device = await wasm.createDevice({ "resource": "wasm-attention-workers", "options": { "threads": 3 } });
    const shape = { "dtype": "float32", "batch": 8, "steps": 64, "positions": 64, "heads": 4, "keyDim": 16, "valueDim": 16, "causal": true, "mask": null };
    // Enough work for the threads (THREAD_WORK), and again until the workers took part.
    const { workerChunks } = device.pool;
    for (let round = 0; round < 50 && device.pool.workerChunks === workerChunks; round++) {
        compare(device, shape);
    }
    assert.ok(device.pool.workerChunks > workerChunks, "the workers computed some heads");
    device.destroy();
});
