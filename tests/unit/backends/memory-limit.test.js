// The limit of a resource's memory (addResource({ memory }), src/core/memory-limit.js) on the CPU
// backends, and over a connection: what it counts, what makes room, how it fails, and how it is
// told. That a model in sections keeps to it is tests/unit/model/sections.test.js's. Also the
// option `api` of "webgpu", as far as it needs no GPU.

import assert from "node:assert/strict";
import { test } from "node:test";
import { limitMemory, limitOf, requireRoom, withoutLimit } from "../../../src/core/memory-limit.js";
import gw from "../../../src/index.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

const samples = waveSamples(40);

async function small(resource, units = 32) {
    const input = new gw.layers.Input({ "shape": [8] });
    const dense = (size, seed, activation) => new gw.layers.Dense({ "units": size, activation, "kernelInitializer": new gw.initializers.HeNormal({ seed }) });
    return gw.model.create({
        "inputs": [input], "outputs": [dense(2, 2).connect(dense(units, 1, "relu").connect(input))], "resources": [resource],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam()
    });
}

const infoOf = async (id) => (await gw.backend.listResources()).find((resource) => resource.id === id);

test("where there is no room, the longest unused plans go first, and never the one in use", () => {
    const freed = [];
    limitMemory("limited", 100);
    const limit = limitOf("limited");
    ["a", "b", "c"].forEach((plan) => limit.use(plan, () => freed.push(plan)));
    limit.use("a", () => freed.push("a"));
    requireRoom("limited", 100);
    assert.deepEqual(freed, [], "there was room");
    withoutLimit("limited", () => requireRoom("limited", 1000));
    assert.deepEqual(freed, [], "looked at without the limit");
    assert.throws(() => requireRoom("limited", 101), (error) => error.name === "OutOfMemoryError" && error.resource === "limited" && /100/.test(error.message));
    assert.deepEqual(freed, ["b", "c"]);
    limitMemory("limited", undefined);
    assert.equal(limitOf("limited"), undefined);
    requireRoom("limited", 1e15);
});

for (const backend of ["js", "wasm"]) {
    test(`a limit of "${backend}" holds over many batch sizes, with the results of no limit`, async () => {
        const free = await gw.backend.addResource({ backend });
        const run = async (id, seen = () => {}) => {
            const model = await small(id);
            const results = [];
            for (const batch of [40, 20, 10, 8, 5, 4, 40]) {
                results.push(await model.fit(arrayDataset(samples, { batch }), { "epochs": 1, "callbacks": { "onBatchEnd": seen } }));
            }
            await model.dispose();
            return results;
        };
        const expected = await run(free);
        // What the largest batch takes alone, found by a limit that nothing reaches.
        const wide = await gw.backend.addResource({ backend, "memory": "1GB" });
        const model = await small(wide);
        await model.fit(arrayDataset(samples, { "batch": 40 }), { "epochs": 1 });
        const needed = gw.memory().bytes[wide];
        await model.dispose();
        const memory = Math.ceil(needed * 1.1);
        const limited = await gw.backend.addResource({ backend, memory });
        let most = 0;
        assert.deepEqual(await run(limited, () => {
            most = Math.max(most, gw.memory().bytes[limited] ?? 0);
        }), expected);
        assert.ok(most > 0 && most <= memory, `${most} of ${memory} bytes`);
        for (const id of [free, wide, limited]) {
            await gw.backend.removeResource(id);
        }
    });

    test(`a step over the limit of "${backend}" fails with the resource, and leaves nothing behind`, async () => {
        const { bytes, tensors } = gw.memory();
        const id = await gw.backend.addResource({ backend, "memory": "2KB" });
        await assert.rejects(async () => {
            const model = await small(id, 256);
            await model.fit(arrayDataset(samples, { "batch": 40 }), { "epochs": 1 }).finally(() => model.dispose());
        }, (error) => error.name === "OutOfMemoryError" && error.resource === id);
        assert.equal(gw.memory().tensors, tensors);
        assert.equal(gw.memory().bytes[id] ?? 0, bytes[id] ?? 0);
        await gw.backend.removeResource(id);
    });
}

test("the limit is told by listResources(), here and to another instance, and checked", async () => {
    const id = await gw.backend.addResource({ "backend": "js", "memory": "1.5MB" });
    const open = await gw.backend.addResource({ "backend": "js" });
    assert.equal((await infoOf(id)).memory, 1.5 * 2 ** 20);
    assert.equal("memory" in await infoOf(open), false);
    const ends = [];
    ends.push(new gw.backend.Channel({ "send": (bytes) => setImmediate(() => ends[1].receive(bytes)) }));
    ends.push(new gw.backend.Channel({ "send": (bytes) => setImmediate(() => ends[0].receive(bytes)) }));
    gw.backend.offerResources(ends[1], { "resources": [id] });
    const options = { "channel": ends[0], "resource": id };
    await assert.rejects(gw.backend.addResource({ "backend": "remote", "memory": "1MB", options }), /limited there/);
    const remote = await gw.backend.addResource({ "backend": "remote", options });
    assert.equal((await infoOf(remote)).memory, 1.5 * 2 ** 20);
    await assert.rejects(gw.backend.addResource({ "backend": "js", "memory": "much" }), TypeError);
    await assert.rejects(gw.backend.addResource({ "backend": "js", "memory": -1 }), TypeError);
    for (const each of [remote, id, open]) {
        await gw.backend.removeResource(each);
    }
    // The limit goes with its resource: the id can be used again without one.
    const again = await gw.backend.addResource({ id, "backend": "js" });
    assert.equal("memory" in await infoOf(again), false);
    await gw.backend.removeResource(again);
});

test("the \"api\" of \"webgpu\" is \"opengl\" or none, also where WebGPU finds no GPU by default", async () => {
    await assert.rejects(gw.backend.addResource({ "backend": "webgpu", "options": { "api": "vulkan" } }), /must be "opengl"/);
    await assert.rejects(gw.backend.addResource({ "backend": "webgpu", "device": 0, "options": { "api": "opengl" } }), /the name of a GPU/);
});
