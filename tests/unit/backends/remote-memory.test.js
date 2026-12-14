// Memory between instances (step 4 of the distribution plan): offerResources({ memory }) limits
// what the other instance's models may allocate on an offered resource, which that instance sees as
// the resource's memory; and gw.memory() there shows what its models hold here, as the last answer
// said.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { CPU } from "../../helpers/helpers.js";
import { linkedChannels } from "../../helpers/links.js";
import { arrayDataset } from "../../helpers/models.js";

const L = gw.layers;

// A resource of this process offered over a channel with `offer` ({ memory }), and the "remote"
// resource that stands for it: { remote, remove() }. `own` is the offered resource's own memory.
async function offered(offer = {}, own = undefined) {
    const { ends } = linkedChannels(gw, { "bandwidth": Infinity, "latency": 0 });
    const local = await gw.backend.addResource({ "backend": CPU.name, ...(own === undefined ? {} : { "memory": own }) });
    gw.backend.offerResources(ends[1], { "resources": [local], ...offer });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": local } });
    return {
        remote,
        "remove": async () => {
            await gw.backend.removeResource(remote);
            await gw.backend.removeResource(local);
        }
    };
}

// 100 x 1000 weights, 400 KB, and Adam's two moments as large.
function wide(resource) {
    const input = new L.Input({ "shape": [100] });
    return gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": 1000 }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "resources": [resource] });
}

const samples = () => arrayDataset(Array.from({ "length": 8 }, (_, index) => ({ "x": Array.from({ "length": 100 }, (__, at) => Math.sin(index + at)), "y": new Array(1000).fill(0.5) })), { "batch": 4 });
const infoOf = (id) => gw.backend.listResources().find((info) => info.id === id);

test("an offer's memory limits what the other instance's models allocate there, and it sees the limit as the resource's", async () => {
    const small = await offered({ "memory": "200KB" });
    assert.equal(infoOf(small.remote).memory, 200 * 1024);
    await assert.rejects(async () => {
        const model = await wide(small.remote);
        try {
            await model.fit(samples(), { "epochs": 1 });
        } finally {
            await model.dispose();
        }
    }, (error) => error.name === "OutOfMemoryError" && /limit|bytes/.test(error.message));
    await small.remove();

    const large = await offered({ "memory": "64MB" });
    const model = await wide(large.remote);
    await model.fit(samples(), { "epochs": 1 });
    const held = gw.memory().bytes[large.remote];
    assert.ok(held > 3 * 400000 && held <= 64 * 1024 * 1024, `${held} bytes held there: the weights, Adam's moments, the plans`);
    await model.dispose();
    await large.remove();
    assert.equal(gw.memory().bytes[large.remote], undefined, "gone with the resource");
});

test("the smaller of the offer's memory and the resource's own counts; an offer's memory must be sizes of offered resources", async () => {
    const both = await offered({ "memory": "10MB" }, "1MB");
    assert.equal(infoOf(both.remote).memory, 1024 * 1024);
    await both.remove();
    const none = await offered();
    assert.equal(infoOf(none.remote).memory, undefined, "no limit without one");
    await none.remove();
    const local = await gw.backend.addResource({ "backend": CPU.name });
    const channel = new gw.backend.Channel({ "send": () => {} });
    assert.throws(() => gw.backend.offerResources(channel, { "resources": [local], "memory": { "gpu9": "1GB" } }), /names resource "gpu9", which it does not offer/);
    assert.throws(() => gw.backend.offerResources(channel, { "resources": [local], "memory": [1] }), /a size for each resource, or sizes by resource id/);
    assert.throws(() => gw.backend.offerResources(channel, { "resources": [local], "memory": "lots" }), /"memory" of offerResources\(\) for/);
    channel.close();
    await gw.backend.removeResource(local);
});
