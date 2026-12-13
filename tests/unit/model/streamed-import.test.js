// import() and importWeights() place a file's weights one by one as they are read (step 1, part b,
// of the model formats plan): a weight is in its variable before the rest of the file has come,
// so that the host never holds every weight of a file together; and a quantized weight, made of
// its codes and its scale, once both are read. The source here hands out small chunks and notes
// each one, and the variable store notes each weight placed.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { MemoryVariableStore, VariableStore } from "../../../src/core/runtime/variables/index.js";
import { exportBytes } from "../../helpers/models.js";

const L = gw.layers;

function threeLayers() {
    const input = new L.Input({ "shape": [8] });
    let last = input;
    for (const [name, units] of [["first", 32], ["second", 32], ["scores", 4]]) {
        last = new L.Dense({ units, name }).connect(last);
    }
    return gw.model.create({ "inputs": [input], "outputs": [last], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() });
}

// A source of `bytes` in chunks of `size`, which notes in `events` each chunk it hands out.
async function* chunked(bytes, size, events) {
    for (let offset = 0; offset < bytes.length; offset += size) {
        events.push("chunk");
        yield bytes.slice(offset, offset + size);
    }
}

// Runs `use` with the CPU stores' place() noting each weight placed in `events` ("js" keeps
// variables in a VariableStore, "wasm" in a MemoryVariableStore: npm run test:wasm).
async function noting(events, use) {
    const stores = [VariableStore, MemoryVariableStore];
    const places = stores.map((Store) => Store.prototype.place);
    stores.forEach((Store, index) => {
        Store.prototype.place = function (name, data) {
            events.push(`place ${name}`);
            return places[index].call(this, name, data);
        };
    });
    try {
        return await use();
    } finally {
        stores.forEach((Store, index) => {
            Store.prototype.place = places[index];
        });
    }
}

// The values of a model's prediction for fixed inputs.
async function predicted(model) {
    const x = new gw.data.Tensor(Float32Array.from({ "length": 16 }, (_, index) => Math.sin(index)), [2, 8]);
    const y = await model.predict(x);
    const values = Array.from(await y.data());
    x.dispose();
    y.dispose();
    return values;
}

test("import() places each weight as the file is read, after the model's variables exist", async () => {
    const source = await threeLayers();
    const bytes = await exportBytes(source);
    const events = [];
    const loaded = await noting(events, () => gw.model.import(chunked(bytes, 256, events)));
    const placed = events.filter((event) => event.startsWith("place"));
    assert.equal(placed.length, 6, "a kernel and a bias for each layer");
    assert.ok(events.indexOf(placed[0]) < events.lastIndexOf("chunk"), "the first weight is placed before the last chunk comes");
    assert.deepEqual(await predicted(loaded), await predicted(source));
    await Promise.all([source.dispose(), loaded.dispose()]);
});

test("importWeights() places each weight as it is read, a quantized one once its codes and scale are", async () => {
    const source = await threeLayers();
    for (const options of [{}, { "quantize": "int8" }, { "format": "pytorch" }]) {
        const chunks = [];
        await source.export((chunk, file) => {
            if (file !== "model.py") {
                chunks.push(chunk);
            }
        }, options);
        const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
        chunks.reduce((offset, chunk) => (bytes.set(chunk, offset), offset + chunk.length), 0);
        const target = await threeLayers();
        const events = [];
        await noting(events, () => target.importWeights(chunked(bytes, 256, events)));
        const placed = events.filter((event) => event.startsWith("place"));
        assert.equal(placed.length, 6, JSON.stringify(options));
        assert.ok(events.indexOf(placed[0]) < events.lastIndexOf("chunk"), `placed while reading, ${JSON.stringify(options)}`);
        const expected = await predicted(source);
        const got = await predicted(target);
        if (options.quantize === undefined) {
            assert.deepEqual(got, expected);
        } else {
            got.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 0.05, "int8 weights predict nearly the same"));
        }
        await target.dispose();
    }
    await source.dispose();
});

test("a file that ends part of the way through leaves the weights read before it, and the rest as they were", async () => {
    const source = await threeLayers();
    const bytes = await exportBytes(source);
    const target = await threeLayers();
    const before = await target.getWeights();
    await assert.rejects(target.importWeights(bytes.slice(0, bytes.length - 8)), /ends in the values of variable "scores\/bias"; it is truncated/);
    const after = await target.getWeights();
    const fromFile = await source.getWeights();
    const names = Object.keys(after);
    assert.deepEqual(await after[names[0]].data(), await fromFile[names[0]].data(), "the first weight came from the file");
    assert.deepEqual(await after[names.at(-1)].data(), await before[names.at(-1)].data(), "the last one did not");
    [before, after, fromFile].forEach((tensors) => Object.values(tensors).forEach((tensor) => tensor.dispose()));
    await assert.rejects(gw.model.import(bytes.slice(0, bytes.length - 8)), /it is truncated/, "import() fails, and frees what it made");
    await Promise.all([source.dispose(), target.dispose()]);
});
