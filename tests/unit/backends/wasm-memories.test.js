// A "wasm" device of several memories: one WebAssembly memory ends at 4 GiB, so a device whose
// values need more has several (src/backend/wasm/memories.js), and a kernel in WebAssembly whose
// operands are in more than one gets them in one for its call (together.js). The tests give
// devices memories of a few pages (setMemoryPages()), so that small models need several: their
// results are those of a device of one memory, bit for bit, on one thread and on several, whose
// workers have instances of the kernels' modules over each memory, and where the threads are
// waited for asynchronously, as on a browser page.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { splitEveryJob } from "../../../src/backend/cpu/threads/run.js";
import { setWaiting } from "../../../src/backend/cpu/threads/start.js";
import { getResource } from "../../../src/backend/registry.js";
import { WasmMemories } from "../../../src/backend/wasm/memories.js";
import { setMemoryPages } from "../../../src/backend/wasm/memory.js";
import { MOVED, together } from "../../../src/backend/wasm/together.js";
import { VALUES } from "../../../src/core/tensor/index.js";
import { assertSameValues } from "../../helpers/helpers.js";

const PAGE = 65536;
const L = gw.layers;

// Memories of `pages` pages at most, for what `make()` makes, which is waited for (a resource's
// device is made after its threads have started).
async function withPages(pages, make) {
    setMemoryPages(pages);
    try {
        return await make();
    } finally {
        setMemoryPages();
    }
}

test("regions go to the first memory that has room, and to a new one when none has", async () => {
    const memories = await withPages(4, () => new WasmMemories());
    const first = memories.allocate(3 * PAGE);
    assert.equal(memories.count, 1);
    const second = memories.allocate(2 * PAGE);
    assert.equal(memories.count, 2, "what the first memory cannot hold starts a second");
    assert.notEqual(second.memory, first.memory);
    assert.deepEqual([first.memory.id, second.memory.id], [0, 1]);
    // The first memory still takes what fits it, and a freed region's room is used again.
    assert.equal(memories.allocate(PAGE / 2).memory, first.memory);
    assert.equal(memories.free(second), true);
    assert.equal(memories.free(second), false, "a region is freed once");
    assert.equal(memories.allocate(4 * PAGE).memory, second.memory);
    assert.equal(memories.count, 2);
    assert.equal(memories.allocatedBytes, 3 * PAGE + PAGE / 2 + 4 * PAGE);
    // Typed arrays are over the region's own memory, and each memory is found by its buffer.
    const array = memories.arrayOf(first, Float32Array);
    assert.equal(array.length, 3 * PAGE / 4);
    assert.equal(memories.of(array.buffer), first.memory);
    assert.equal(memories.of(new ArrayBuffer(8)), null);
    // No memory holds a region larger than one memory: the error says so, and nothing is kept.
    assert.throws(() => memories.allocate(4 * PAGE + 1), (error) => error instanceof RangeError && /One value of 262145 bytes does not fit a WebAssembly memory, which holds at most 262144 bytes/.test(error.message));
    assert.equal(memories.count, 2);
});

test("a device of one memory by default: its memories end at 4 GiB", () => {
    const memories = new WasmMemories();
    assert.equal(memories.first.capacity, 2 ** 32);
    assert.equal(memories.first.room, 2 ** 32 - 2 ** 26, "but its last 64th, which kernels' calls borrow");
    memories.allocate(40 * PAGE);
    assert.equal(memories.count, 1);
    assert.throws(() => memories.allocate(2 ** 32 + 1), RangeError);
});

test("operands in several memories are brought together where most of their bytes are, and written back", async () => {
    for (const shared of [false, true]) {
        // Two full memories of 8 pages: a, b (3 pages), a small value and what fills it in the
        // first; out (2 pages) and 6 pages more in the second.
        const memories = await withPages(8, () => new WasmMemories({ shared }));
        const regions = [2 * PAGE, PAGE, 4 * PAGE, 64, PAGE - 64, 2 * PAGE, 5 * PAGE, PAGE].map((bytes) => memories.allocate(bytes));
        assert.deepEqual(regions.map((region) => region.memory.id), [0, 0, 0, 0, 0, 1, 1, 1]);
        const [a, b, , small, , out] = regions.map((region) => memories.arrayOf(region, Float32Array));
        a.fill(1.5);
        b.fill(-2);
        assert.equal(together(memories, "r", [a, b], [a]), null, "operands of one memory stay as they are");
        const generation = memories.generation;
        const before = { ...MOVED };
        // Neither memory has room for the other's operands: all three go to the memory apart.
        let moved = together(memories, "r", [a, b], [out]);
        const apart = memories.of(moved.of(out).buffer);
        assert.ok(apart !== null && apart !== regions[0].memory && apart !== regions[5].memory);
        assert.ok([a, b].every((array) => memories.of(moved.of(array).buffer) === apart && moved.of(array)[7] === array[7]));
        moved.of(out).fill(7);
        moved.finish();
        assert.ok(out.every((value) => value === 7), "what was written is copied back");
        assert.ok(memories.of(a.buffer) === regions[0].memory && memories.of(out.buffer) === regions[5].memory, "the arrays are still known by their memories");
        assert.equal(MOVED.calls, before.calls + 1);
        assert.equal(MOVED.bytes, before.bytes + 5 * PAGE, "a and b in, out back");
        // With room in the second memory, only the smaller operands move, into regions borrowed
        // there and given back.
        memories.free(regions[7]);
        small.set([3, 4]);
        const held = regions[5].memory.allocatedBytes;
        moved = together(memories, "r", [small], [out], null);
        assert.ok(moved.of(out) === out, "the larger operand stays");
        assert.equal(memories.of(moved.of(small).buffer), regions[5].memory);
        assert.deepEqual([...moved.of(small).subarray(0, 2)], [3, 4]);
        assert.ok(regions[5].memory.allocatedBytes > held);
        moved.finish();
        assert.equal(regions[5].memory.allocatedBytes, held);
        // A kernel that failed writes nothing back.
        moved = together(memories, "r", [out], [small]);
        moved.of(small).fill(9);
        moved.finish(true);
        assert.deepEqual([...small.subarray(0, 2)], [3, 4]);
        assert.equal(memories.generation, generation, "no memory that holds values grew: their arrays stay valid");
        assert.equal(a[5], 1.5);
        // Operands that no memory holds together: the public error, of the resource.
        const large = [0, 1, 2].map(() => memories.allocate(3 * PAGE)).map((region) => memories.arrayOf(region, Uint8Array));
        assert.throws(() => together(memories, "r", large.slice(0, 2), [large[2]]), (error) => error instanceof gw.errors.OutOfMemoryError && /"r" could not allocate 589824 bytes/.test(error.message));
    }
});

test("the last 64th of a memory is kept for borrowed regions; an unshared memory grows for them between steps", async () => {
    for (const shared of [false, true]) {
        const memories = await withPages(128, () => new WasmMemories({ shared }));
        const { first } = memories;
        assert.deepEqual([first.capacity, first.room], [128 * PAGE, 126 * PAGE]);
        // Values fill the first memory but its last two pages, and go on in a second one.
        assert.equal(memories.allocate(126 * PAGE).memory, first);
        assert.equal(memories.allocate(PAGE).memory.id, 1);
        assert.equal(first.byteLength, 126 * PAGE);
        let regions = memories.borrow(first, [PAGE, 64]);
        if (!shared) {
            // Growing it now would detach the arrays of the step that runs: the next step finds the room.
            assert.equal(regions, null);
            const { generation } = memories;
            memories.settle();
            assert.ok(memories.generation > generation);
            regions = memories.borrow(first, [PAGE, 64]);
        }
        assert.ok(regions.every((region) => region.memory === first && region.offset >= 126 * PAGE));
        assert.equal(first.byteLength, 128 * PAGE);
        memories.giveBack(regions);
        assert.equal(memories.allocate(PAGE).memory.id, 1, "values do not take the pages kept");
        assert.equal(memories.borrow(first, [3 * PAGE]), null, "and no more than those are lent");
        memories.settle();
        assert.equal(memories.count, 2);
    }
});

// An image model: convolutions with a bias, batch normalization, max pooling, a mean, Dense.
function imageModel(resource) {
    const input = new L.Input({ "shape": [12, 12, 3] });
    let x = new L.Conv2D({ "filters": 8, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
    x = new L.BatchNormalization().connect(x);
    x = new L.MaxPooling2D({ "poolSize": 2 }).connect(x);
    x = new L.Conv2D({ "filters": 24, "kernelSize": 3, "padding": "same" }).connect(x);
    x = new L.GlobalAveragePooling2D().connect(x);
    x = new L.Dense({ "units": 64, "activation": "tanh" }).connect(x);
    const output = new L.Dense({ "units": 4 }).connect(x);
    return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), "resources": [resource] });
}

const imageSample = (index) => ({
    "x": new gw.data.Tensor(Float32Array.from({ "length": 12 * 12 * 3 }, (_, k) => Math.sin(index * 1.3 + k * 0.37)), [12, 12, 3]),
    "y": new gw.data.Tensor([0, 1, 2, 3].map((k) => Math.cos(index + k)), [4])
});

// A language model: a table of tokens, positions, attention, layer normalization, Dense, the
// scores from the table (tied).
function textModel(resource) {
    const input = new L.Input({ "shape": [24], "dtype": "int32" });
    const tokens = new L.Embedding({ "inputDim": 61, "outputDim": 32 });
    let x = new L.PositionEmbedding().connect(tokens.connect(input));
    const attended = new L.MultiHeadAttention({ "heads": 4, "keyDim": 8, "causal": true }).connect(new L.LayerNormalization().connect(x));
    x = new L.Add().connect(x, attended);
    const hidden = new L.Dense({ "units": 64, "activation": "gelu" }).connect(new L.LayerNormalization().connect(x));
    x = new L.Add().connect(x, new L.Dense({ "units": 32 }).connect(hidden));
    const scores = new L.Dense({ "units": 61, "tiedTo": tokens, "useBias": false }).connect(x);
    return gw.model.create({ "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01 }), "resources": [resource] });
}

function textSample(index) {
    const made = Int32Array.from({ "length": 25 }, (_, k) => (index * 31 + k * 7 + 3) % 61);
    return { "x": new gw.data.Tensor(made.slice(0, 24), [24], { "dtype": "int32" }), "y": new gw.data.Tensor(made.slice(1), [24], { "dtype": "int32" }) };
}

// Trains a model for three epochs of two batches of 8 on a resource, predicts a batch, and returns
// the predictions and every weight as typed arrays, [[name, values]] in the model's order (a
// layer's name counts the layers made before it, so the names of two models differ).
async function trained(create, sample, resource) {
    const model = await create(resource);
    const dataset = new gw.data.Dataset(async (index) => sample(index), { "batch": 8 });
    dataset.add(...Array.from({ "length": 16 }, (_, index) => index));
    await model.fit(dataset, { "epochs": 3 });
    const samples = [0, 1, 2, 3, 4].map((index) => sample(index + 20).x);
    const batch = new gw.data.Tensor(samples.flatMap((tensor) => [...tensor[VALUES]]), [5, ...samples[0].shape], { "dtype": samples[0].dtype });
    const prediction = await model.predict(batch);
    const weights = await model.getWeights();
    const results = [["prediction", prediction[VALUES].slice()], ...Object.entries(weights).map(([name, tensor]) => [name, tensor[VALUES].slice()])];
    [prediction, batch, ...samples, ...Object.values(weights)].forEach((tensor) => tensor.dispose());
    dataset.dispose();
    await model.dispose();
    return results;
}

// A resource of `threads` threads whose memories hold 6 pages, 384 KiB: the models' steps and
// weights need a few times that. Its threads share every job, however small, so that the workers
// compute in every memory; `waiting` "async" makes it wait for them as a page's main thread does.
async function smallMemories(threads, waiting) {
    setWaiting(waiting);
    try {
        const resource = await withPages(6, () => gw.backend.addResource({ "backend": "wasm", "options": { threads } }));
        if (threads > 1) {
            splitEveryJob(getResource(resource).device.pool);
        }
        return resource;
    } finally {
        setWaiting(null);
    }
}

for (const [threads, waiting] of [[1, null], [3, null], [3, "async"]]) {
    test(`models whose values need several memories train and predict as in one, bit for bit, on ${threads} thread${threads === 1 ? "" : "s"}${waiting === null ? "" : " waited for asynchronously"}`, async () => {
        const one = await gw.backend.addResource({ "backend": "wasm", "options": { threads } });
        const several = await smallMemories(threads, waiting);
        assert.equal(getResource(several).device.asynchronous, waiting === "async");
        try {
            for (const [name, create, sample] of [["an image model", imageModel, imageSample], ["a language model", textModel, textSample]]) {
                const expected = await trained(create, sample, one);
                const before = { ...MOVED };
                const actual = await trained(create, sample, several);
                assert.ok(MOVED.calls > before.calls && MOVED.bytes > before.bytes, `${name}: kernels' operands were in several memories`);
                assert.equal(actual.length, expected.length);
                expected.forEach(([key, values], index) => assertSameValues(actual[index][1], values, `${name}, ${key}`));
            }
            assert.equal(getResource(one).device.memoryCount, 1);
            assert.ok(getResource(several).device.memoryCount >= 2, `${getResource(several).device.memoryCount} memories`);
        } finally {
            await gw.backend.removeResource(one);
            await gw.backend.removeResource(several);
        }
    });
}

test("a value larger than a memory, and memory that ends, are the resource's OutOfMemoryError", async () => {
    const resource = await withPages(16, () => gw.backend.addResource({ "backend": "wasm" }));
    try {
        const { device } = getResource(resource);
        assert.throws(() => device.allocate(16 * PAGE + 1), (error) => error instanceof gw.errors.OutOfMemoryError && /does not fit a WebAssembly memory, which holds at most 1048576 bytes/.test(error.cause.message));
        const region = device.allocate(16 * PAGE);
        assert.equal(gw.memory().bytes[resource], 16 * PAGE);
        device.free(region);
        assert.equal(gw.memory().bytes[resource] ?? 0, 0);
    } finally {
        await gw.backend.removeResource(resource);
    }
});
