import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { BATCHES } from "../../../src/data/dataset.js";
import { VALUES } from "../../../src/core/tensor/index.js";

const { Tensor, Dataset } = gw.data;

// A loader for definitions that are plain numbers: x = [n, n], y = [n * 10].
function numberLoader(calls = []) {
    return async (n) => {
        calls.push(n);
        return { "x": new Tensor([n, n], [2]), "y": new Tensor([n * 10], [1]) };
    };
}

// Collects the batches of an epoch as plain data, and disposes them.
async function batchesOf(dataset, epoch = 0) {
    const batches = [];
    for await (const batch of dataset[BATCHES](epoch)) {
        batches.push({
            "size": batch.size,
            "xShape": [...batch.x[0].shape],
            "x": Array.from(await batch.x[0].data()),
            "y": Array.from(await batch.y[0].data())
        });
        batch.dispose();
    }
    return batches;
}

test("samples are stacked into batches with a leading batch dimension", async () => {
    const dataset = new Dataset(numberLoader(), { "batch": 2 });
    dataset.add(1, 2, 3, 4, 5);
    assert.equal(dataset.size, 5);

    const batches = await batchesOf(dataset);
    assert.equal(batches.length, 3);
    assert.deepEqual(batches[0], { "size": 2, "xShape": [2, 2], "x": [1, 1, 2, 2], "y": [10, 20] });
    // The last batch is smaller.
    assert.deepEqual(batches[2], { "size": 1, "xShape": [1, 2], "x": [5, 5], "y": [50] });
});

test("a batch of one sample on the host is the sample's values, not a copy, and its dispose leaves them", async () => {
    // A graph network's one sample, the whole graph, kept by the cache and fed every step.
    const values = new Float32Array([1, 2, 3, 4, 5, 6]);
    const dataset = new Dataset(async () => ({ "x": new Tensor(values, [2, 3]), "y": new Tensor([7], [1]) }), { "cacheMemory": 1024 });
    dataset.add(0);
    for (const epoch of [0, 1]) {
        for await (const batch of dataset[BATCHES](epoch)) {
            assert.deepEqual(batch.x[0].shape, [1, 2, 3]);
            assert.equal(batch.x[0][VALUES], values);
            batch.dispose();
        }
    }
    assert.deepEqual(Array.from(values), [1, 2, 3, 4, 5, 6]);
    dataset.dispose();
});

test("dropRemainder skips a smaller last batch", async () => {
    const dataset = new Dataset(numberLoader(), { "batch": 2, "dropRemainder": true });
    dataset.add(1, 2, 3, 4, 5);
    const batches = await batchesOf(dataset);
    assert.equal(batches.length, 2);
    assert.ok(batches.every((batch) => batch.size === 2));
});

test("the default is one sample per batch, in the order added", async () => {
    const dataset = new Dataset(numberLoader());
    dataset.add(3, 1, 2);
    assert.deepEqual((await batchesOf(dataset)).map((batch) => batch.y[0]), [30, 10, 20]);
});

test("shuffle gives a different, repeatable order every epoch", async () => {
    const order = async (dataset, epoch) => (await batchesOf(dataset, epoch)).flatMap((batch) => batch.y);
    const make = (seed) => {
        const dataset = new Dataset(numberLoader(), { "batch": 4, "shuffle": true, seed });
        dataset.add(...Array.from({ "length": 20 }, (_, index) => index));
        return dataset;
    };
    const first = await order(make(1), 0);
    assert.deepEqual([...first].sort((a, b) => a - b), Array.from({ "length": 20 }, (_, index) => index * 10));
    assert.notDeepEqual(first, [...first].sort((a, b) => a - b));
    assert.deepEqual(await order(make(1), 0), first);
    assert.notDeepEqual(await order(make(1), 1), first);
    assert.notDeepEqual(await order(make(2), 0), first);
});

test("split moves a seeded share into a new dataset", async () => {
    const make = () => {
        const dataset = new Dataset(numberLoader(), { "batch": 100, "seed": 3 });
        dataset.add(...Array.from({ "length": 10 }, (_, index) => index));
        return dataset;
    };
    const training = make();
    const validation = training.split(0.3);
    assert.equal(training.size, 7);
    assert.equal(validation.size, 3);

    const [trainBatch] = await batchesOf(training);
    const [validationBatch] = await batchesOf(validation);
    // Nothing is lost or duplicated, and each part keeps the order of adding.
    assert.deepEqual([...trainBatch.y, ...validationBatch.y].sort((a, b) => a - b), [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]);
    assert.deepEqual(trainBatch.y, [...trainBatch.y].sort((a, b) => a - b));

    // The same seed splits the same way.
    const again = make();
    const [validationAgain] = await batchesOf(again.split(0.3));
    assert.deepEqual(validationAgain.y, validationBatch.y);

    // Definitions added later go only to the dataset they are added to.
    training.add(100);
    assert.equal(training.size, 8);
    assert.equal(validation.size, 3);

    assert.throws(() => training.split(1.5), /between 0 and 1/);
    assert.equal(make().split(0).size, 0);
    assert.equal(make().split(1).size, 10);
});

test("cacheMemory keeps loaded samples up to the limit", async () => {
    // Each sample is 3 float32 values: 12 bytes. The cache holds two of them.
    const calls = [];
    const dataset = new Dataset(numberLoader(calls), { "batch": 2, "cacheMemory": 24 });
    dataset.add(1, 2, 3);
    await batchesOf(dataset);
    await batchesOf(dataset);
    // 1 and 2 are loaded once; 3 does not fit and is loaded for every epoch.
    assert.deepEqual(calls, [1, 2, 3, 3]);

    const before = gw.memory().tensors;
    dataset.dispose();
    assert.equal(gw.memory().tensors, before - 4);
    // The dataset still works after dispose.
    await batchesOf(dataset);
    assert.deepEqual(calls, [1, 2, 3, 3, 1, 2, 3]);
    dataset.dispose();
});

test("without a cache, every epoch loads again and nothing is kept", async () => {
    const calls = [];
    const before = gw.memory();
    const dataset = new Dataset(numberLoader(calls), { "batch": 2 });
    dataset.add(1, 2, 3);
    await batchesOf(dataset);
    await batchesOf(dataset);
    assert.equal(calls.length, 6);
    assert.deepEqual(gw.memory(), before);
});

test("concurrency limits how many loader calls run at once", async () => {
    let running = 0;
    let most = 0;
    const loader = async (n) => {
        running++;
        most = Math.max(most, running);
        await new Promise((resolve) => setTimeout(resolve, 5));
        running--;
        return { "x": new Tensor([n], [1]), "y": new Tensor([n], [1]) };
    };
    const dataset = new Dataset(loader, { "batch": 6, "concurrency": 3 });
    dataset.add(1, 2, 3, 4, 5, 6);
    const [batch] = await batchesOf(dataset);
    assert.equal(most, 3);
    // The order of samples does not depend on which load finished first.
    assert.deepEqual(batch.y, [1, 2, 3, 4, 5, 6]);
});

test("several inputs and outputs are arrays, and dtypes are kept", async () => {
    const dataset = new Dataset(async (n) => ({
        "x": [new Tensor([n], [1]), new Tensor([n, n, n, n], [2, 2], { "dtype": "int32" })],
        "y": [new Tensor([n], [1], { "dtype": "fp8_e4m3" })]
    }), { "batch": 2 });
    dataset.add(1, 2);
    for await (const batch of dataset[BATCHES]()) {
        assert.equal(batch.x.length, 2);
        assert.deepEqual(batch.x[1].shape, [2, 2, 2]);
        assert.equal(batch.x[1].dtype, "int32");
        assert.equal(batch.y[0].dtype, "fp8_e4m3");
        assert.deepEqual(Array.from(await batch.y[0].data()), [1, 2]);
        batch.dispose();
    }
});

test("problems with the loader are reported with the definition", async () => {
    const failing = new Dataset(async (definition) => {
        if (definition.file === "missing.bin") {
            throw new Error("file not found");
        }
        return { "x": new Tensor([1], [1]), "y": new Tensor([1], [1]) };
    }, { "batch": 2 });
    failing.add({ "file": "ok.bin" }, { "file": "missing.bin" });
    const before = gw.memory();
    await assert.rejects(batchesOf(failing), /loader failed for definition \{"file":"missing.bin"\}: file not found/);
    // The sample that did load was freed.
    assert.deepEqual(gw.memory(), before);

    const wrongType = new Dataset(async () => ({ "x": [1, 2], "y": new Tensor([1], [1]) }));
    wrongType.add("a");
    await assert.rejects(batchesOf(wrongType), /"x" is not/);

    const nothing = new Dataset(async () => undefined);
    nothing.add("a");
    await assert.rejects(batchesOf(nothing), /must return \{ x, y \}/);

    const uneven = new Dataset(async (n) => ({ "x": new Tensor(new Array(n).fill(0), [n]), "y": new Tensor([1], [1]) }), { "batch": 2 });
    uneven.add(2, 3);
    await assert.rejects(batchesOf(uneven), /must have the same shapes and dtypes/);
});

test("options are validated", () => {
    assert.throws(() => new Dataset("loader"), /needs a loader function/);
    assert.throws(() => new Dataset(numberLoader(), { "batch": 0 }), /"batch" must be a positive integer/);
    assert.throws(() => new Dataset(numberLoader(), { "concurrency": 1.5 }), /"concurrency" must be a positive integer/);
    assert.throws(() => new Dataset(numberLoader(), { "cacheMemory": -1 }), /"cacheMemory"/);
    assert.throws(() => new Dataset(numberLoader(), { "seed": 0.5 }), /"seed" must be an integer/);
    // An option that is none is refused, not ignored.
    assert.throws(() => new Dataset(numberLoader(), { "batchSize": 4 }), /Dataset options: there is no option "batchSize"\. The options: seed, cacheMemory, batch, shuffle, dropRemainder, concurrency, remoteLoader\./);
    assert.throws(() => new Dataset(numberLoader(), null), /Dataset options must be an object/);
});

test("split() during a pass: each dataset counts the samples of its own definitions", async () => {
    // 12 bytes a sample; a cache holds three.
    const calls = [];
    const before = gw.memory().tensors;
    const dataset = new Dataset(numberLoader(calls), { "cacheMemory": 36 });
    dataset.add(1, 2, 3, 4);
    const pass = dataset[BATCHES](0);
    (await pass.next()).value.dispose();
    // The pass goes on over all four, also those that are the other dataset's now.
    const other = dataset.split(0.5);
    for await (const batch of pass) {
        batch.dispose();
    }
    const moved = (await batchesOf(other)).map((batch) => batch.x[0]);
    assert.ok(moved.includes(2) || moved.includes(3), "the pass loaded and kept a moved definition after split()");
    // With everything freed, each cache is empty again: three samples fit the first one's.
    other.dispose();
    dataset.dispose();
    assert.equal(gw.memory().tensors, before);
    dataset.add(5);
    await batchesOf(dataset);
    calls.length = 0;
    await batchesOf(dataset);
    assert.deepEqual(calls, []);
    dataset.dispose();
    assert.equal(gw.memory().tensors, before);
});
