// Edge cases of the link that a remote resource's connection measures (src/backend/remote/link.js,
// connection.js): its bandwidth and latency, given by listResources() once both are known, each a
// bug that was fixed.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { CPU } from "../../helpers/helpers.js";
import { linkedChannels } from "../../helpers/links.js";
import { arrayDataset } from "../../helpers/models.js";

// Trains a model on `remote` for two epochs, with samples of 80 KB a batch: every step is a large
// request. Resolves to the link that listResources() then gives for it.
async function linkAfterTraining(remote) {
    const input = new gw.layers.Input({ "shape": [5000] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2 }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD(), "resources": [remote] });
    await model.fit(arrayDataset(Array.from({ "length": 16 }, () => ({ "x": new Array(5000).fill(0.1), "y": [0, 1] })), { "batch": 4 }), { "epochs": 2 });
    const { link } = gw.backend.listResources().find((info) => info.id === remote);
    await model.dispose();
    return link;
}

test("a link is measured although the handshake waited for the other instance to start", async () => {
    // The other side offers its resource 300 ms late, as a worker that loads the library does: its
    // channel holds the handshake until then, whose round trip looks like 300 ms of latency, which
    // the pings after it correct.
    const { ends } = linkedChannels(gw, { "bandwidth": 20e6, "latency": 0.002 });
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    setTimeout(() => gw.backend.offerResources(ends[1], { "resources": [offered] }), 300);
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    const link = await linkAfterTraining(remote);
    // Not the handshake's 300 ms: a busy CPU (other test files beside this one) stretches the
    // 2 ms of the link's timers, to 15 ms once.
    assert.ok(link !== undefined && link.latency < 0.05, JSON.stringify(link));
    await gw.backend.removeResource(remote);
    await gw.backend.removeResource(offered);
});

// A fixed bug: the pings after the handshake measured the latency, and no small request came again
// until the next ping, 64 requests later. Where they measured it too long (on CI's run #123, a
// runner busy with other test files made 7 ms of a link's 2 ms), every step's transfer was shorter
// than its round trip of latency, which gives no bandwidth, and the link stayed unmeasured. Such a
// transfer now has the connection ping again.
test("a link is measured although its latency fell after the pings that followed the handshake", async () => {
    // 50 ms for the handshake and its pings, 2 ms from then on: what the busy runner did, by design.
    const network = { "bandwidth": 20e6, "latency": 0.05 };
    const { ends } = linkedChannels(gw, network);
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    network.latency = 0.002;
    const link = await linkAfterTraining(remote);
    // Below the pings' 50 ms: a ping after them measured it again.
    assert.ok(link !== undefined && link.latency < 0.04, JSON.stringify(link));
    await gw.backend.removeResource(remote);
    await gw.backend.removeResource(offered);
});
