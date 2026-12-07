// The CPU backends' attention and its gradient ("js": src/backend/js/kernels/attention*.js;
// "wasm": src/backend/wasm/kernels/attention*.js), bit for bit the interpreter's results, in
// float32 and float64, causal or not, with masks of every shape that broadcasts to the scores, a
// query of another length than the key's, keys and values of other sizes, lengths that leave
// blocks of 4 incomplete, NaN and infinities among the values, on one thread and on three; and
// with a NaN or an infinity where the causal mask hides it from most steps, where a term that the
// kernels leave out when it is zero is not (attention-bounds.js).

import assert from "node:assert/strict";
import { test } from "node:test";
import js from "../src/backend/js/index.js";
import wasm from "../src/backend/wasm/index.js";
import { Random } from "../src/core/random.js";
import { Executable } from "../src/core/runtime/executable/index.js";
import { run } from "../src/core/runtime/interpreter.js";
import { Tensor, VALUES } from "../src/core/tensor/index.js";
import { assertSameValues, newGraph, sizeOf, untilWorkersCompute } from "./helpers.js";

const BACKENDS = { js, wasm };
const random = new Random(23, "cpu-attention");

// Random values; with `specials` null, a NaN at index 3 and an infinity at index 7 (where there
// are so many), at positions and steps that every step sees; otherwise [index, value] pairs.
function numbers(count, specials = null) {
    const values = Array.from({ "length": count }, () => random.normal());
    for (const [index, value] of specials ?? [[3, NaN], [7, Infinity]]) {
        if (index < count) {
            values[index] = value;
        }
    }
    return values;
}

// Where a mask is false, by its index: some steps see nothing, which weighs every position alike.
const SOME_HIDDEN = (index) => index % 4 === 1 || index < 2;

// attention and attentionGrad of one form, compared with the interpreter; returns their kernels.
// `special` (or null) is [operand, value]: that value at the first number of the operand's last
// row of the first head of the first sample, and no other NaN or infinity. `hidden(index)` says
// where the mask (if any) is false.
function compare(backend, device, { dtype, batch, steps, positions, heads, keyDim, valueDim, causal, mask, special = null, hidden = SOME_HIDDEN }) {
    const { graph, ops } = newGraph();
    const shapes = {
        "query": [batch, steps, heads, keyDim], "key": [batch, positions, heads, keyDim],
        "value": [batch, positions, heads, valueDim], "gradient": [batch, steps, heads, valueDim]
    };
    const [query, key, value] = ["query", "key", "value"].map((name) => ops.input(name, shapes[name], dtype));
    const allowed = mask === null ? null : ops.input("mask", mask, "bool");
    const output = ops.attention(query, key, value, allowed, causal);
    const gradient = ops.input("gradient", shapes.gradient, dtype);
    const grads = ops.attentionGrad(query, key, value, allowed ?? ops.constant(1, [], "bool"), output, gradient, causal);
    const feeds = Object.fromEntries(Object.entries(shapes).map(([name, shape]) => {
        const [, length, , size] = shape;
        const specials = special === null ? null : (special[0] === name ? [[(length - 1) * heads * size, special[1]]] : []);
        return [name, new Tensor(numbers(sizeOf(shape), specials), shape, { dtype })];
    }));
    if (mask !== null) {
        feeds.mask = new Tensor(Array.from({ "length": sizeOf(mask) }, (_, index) => (hidden(index) ? 0 : 1)), mask, { "dtype": "bool" });
    }
    const fetches = [output, grads];
    const expected = run(graph, { feeds, fetches });
    const executable = new Executable(graph, { fetches }, { backend, device });
    const actual = executable.run({ feeds });
    const form = `${backend}, ${dtype}, [${steps}, ${positions}, ${heads}, ${keyDim}, ${valueDim}], causal ${causal}, mask ${mask}, special ${special}`;
    expected.forEach((tensor, index) => assertSameValues(actual[index][VALUES], tensor[VALUES], `${form}, fetch ${index}`));
    const kernels = executable.plan().nodes.filter((node) => node.op.startsWith("attention")).map((node) => node.kernel);
    [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    executable.dispose();
    return kernels;
}

// Self-attention, cross-attention (a query of another length), keys and values of other sizes,
// lengths of 1 and lengths that are not multiples of 4.
const SIZES = [[13, 13, 2, 8, 8], [5, 11, 3, 4, 6], [9, 2, 1, 16, 3], [1, 1, 1, 1, 1], [7, 6, 2, 3, 5]];

for (const backend of ["js", "wasm"]) {
    const kernels = [`${backend}.attention.heads`, `${backend}.attentionGrad.heads`];
    for (const threads of [1, 3]) {
        test(`${backend}: attention and its gradient on ${threads} thread${threads === 1 ? "" : "s"}: every form, bit for bit`, async () => {
            const device = await BACKENDS[backend].createDevice({ "resource": `cpu-attention-${backend}-${threads}`, "options": { threads } });
            const batch = 3;
            for (const dtype of ["float32", "float64"]) {
                for (const causal of [false, true]) {
                    for (const [steps, positions, heads, keyDim, valueDim] of SIZES) {
                        for (const mask of [null, [positions], [steps, positions], [batch, 1, 1, positions], [batch, 1, steps, positions], [batch, heads, steps, positions]]) {
                            assert.deepEqual(compare(backend, device, { dtype, batch, steps, positions, heads, keyDim, valueDim, causal, mask }), kernels);
                        }
                    }
                }
            }
            device.destroy();
        });
    }

    test(`${backend}: a NaN or an infinity where the causal or a padding mask hides it gives what the decomposition gives`, async () => {
        const device = await BACKENDS[backend].createDevice({ "resource": `cpu-attention-${backend}-specials`, "options": { "threads": 1 } });
        const batch = 2;
        for (const dtype of ["float32", "float64"]) {
            for (const special of [["value", NaN], ["value", -Infinity], ["key", Infinity], ["key", NaN], ["query", NaN], ["gradient", Infinity]]) {
                // The causal mask; a padding mask that hides the last 3 of 12 positions; both.
                for (const [causal, mask] of [[true, null], [false, [batch, 1, 1, 12]], [true, [12]]]) {
                    const form = { dtype, batch, "steps": 12, "positions": 12, "heads": 2, "keyDim": 4, "valueDim": 6, causal, mask, special, "hidden": (index) => index % 12 >= 9 };
                    assert.deepEqual(compare(backend, device, form), kernels);
                }
            }
        }
        device.destroy();
    });

    test(`${backend}: attention at shakespeare's shapes, bit for bit, on 1 thread and on 3`, async () => {
        for (const threads of [1, 3]) {
            const device = await BACKENDS[backend].createDevice({ "resource": `cpu-attention-${backend}-shakespeare-${threads}`, "options": { threads } });
            const form = { "dtype": "float32", "batch": 4, "steps": 64, "positions": 64, "heads": 4, "keyDim": 16, "valueDim": 16, "causal": true, "mask": null };
            assert.deepEqual(compare(backend, device, form), kernels);
            assert.deepEqual(compare(backend, device, { ...form, "special": ["value", NaN] }), kernels);
            device.destroy();
        }
    });

    test(`${backend}: attention on several threads, the workers computing heads`, async () => {
        const device = await BACKENDS[backend].createDevice({ "resource": `cpu-attention-${backend}-workers`, "options": { "threads": 3 } });
        const shape = { "dtype": "float32", "batch": 8, "steps": 64, "positions": 64, "heads": 4, "keyDim": 16, "valueDim": 16, "causal": true, "mask": null };
        // Enough work for the threads (THREAD_WORK), and again until the workers took part.
        untilWorkersCompute(device, () => compare(backend, device, shape), "the heads");
        device.destroy();
    });
}
