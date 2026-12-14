// Generation with a model in sections (step 14 of the distribution plan): the decoding pass runs
// stage by stage on the sections, each layer's states (attention's keys and values, a recurrent
// layer's states) staying on the section that holds it between tokens. On the CPU, a model in 2
// and 3 sections decodes bit for bit as on one resource, token by token and with a prompt at once,
// and agrees with its own predictions.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { decodeMessage } from "../../../src/backend/remote/messages.js";
import { decodingAgrees, generationModel, TOKENS } from "../../helpers/generation-models.js";
import { linkedChannels } from "../../helpers/links.js";

// The scores of a decoder fed TOKENS token by token, then again from the start with a prompt of five.
async function decoded(model) {
    const decoder = model.decoder();
    const scores = [];
    try {
        for (let position = 0; position < TOKENS[0].length; position++) {
            const result = await decoder.feed(TOKENS.map((tokens) => [tokens[position]]));
            scores.push(Array.from(await result.data()));
            result.dispose();
        }
        await decoder.reset();
        const prompt = await decoder.feed(TOKENS.map((tokens) => tokens.slice(0, 5)));
        scores.push(Array.from(await prompt.data()));
        prompt.dispose();
    } finally {
        await decoder.dispose?.();
    }
    return scores;
}

const spread = (names, resources) => Object.fromEntries(names.map((name, index) => [name, resources[Math.floor(index * resources.length / names.length)]]));

for (const kind of ["attention", "rotary", "recurrent", "mixed"]) {
    test(`a ${kind} model in sections generates bit for bit as on one resource`, async () => {
        const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "wasm" }), await gw.backend.addResource({ "backend": "js" })];
        const whole = await generationModel(kind, { "resources": [ids[0]] });
        const weights = await whole.getWeights();
        const expected = await decoded(whole);
        await whole.dispose();
        for (const count of [2, 3]) {
            // The layers of the next model: unnamed ones are numbered one more than a probe's.
            const probe = await generationModel(kind, { "resources": [ids[0]], "distribution": "sections" });
            const layers = probe.distribution().resources[0].layers.map((name) => name.replace(/_(\d+)$/, (_, number) => `_${Number(number) + 1}`));
            await probe.dispose();
            const model = await generationModel(kind, { "resources": ids.slice(0, count), "distribution": { "mode": "sections", "layers": spread(layers, ids.slice(0, count)) } });
            assert.equal(model.distribution().resources.length, count);
            // The same weights, by their order: each model numbers its unnamed layers anew.
            const own = Object.keys(await model.getWeights().then((tensors) => {
                Object.values(tensors).forEach((tensor) => tensor.dispose());
                return tensors;
            }));
            await model.setWeights(Object.fromEntries(Object.values(weights).map((tensor, index) => [own[index], tensor])));
            assert.deepEqual(await decoded(model), expected, `${count} sections`);
            await decodingAgrees(model);
            await model.dispose();
        }
        Object.values(weights).forEach((tensor) => tensor.dispose());
        for (const id of ids) {
            await gw.backend.removeResource(id);
        }
    });
}

test("the states stay on the section of their layer: a token's answers from another instance carry less than its key and value cache", async () => {
    const { ends } = linkedChannels(gw, { "bandwidth": Infinity, "latency": 0 });
    let values = 0;
    const receive = ends[0].receive.bind(ends[0]);
    ends[0].receive = (bytes) => {
        const { header, tensors } = decodeMessage(bytes.slice());
        if (header.type === "result") {
            values += tensors.reduce((sum, tensor) => sum + tensor.shape.reduce((product, size) => product * size, 1), 0);
        }
        tensors.forEach((tensor) => tensor.dispose());
        receive(bytes);
    };
    const offered = await gw.backend.addResource({ "backend": "js" });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const local = await gw.backend.addResource({ "backend": "js" });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    // The attention layer, and so its keys and values, on the other instance.
    const model = await generationModel("attention", { "resources": [local, remote], "distribution": { "mode": "sections", "layers": { "embedding": local, "positions": local, "attention": remote } } });
    const decoder = model.decoder();
    (await decoder.feed(TOKENS.map((tokens) => [tokens[0]]))).dispose();
    const before = values;
    (await decoder.feed(TOKENS.map((tokens) => [tokens[1]]))).dispose();
    // Its keys and values: 2 sequences, a context of 8, 2 heads of 4, twice: 256 values.
    assert.ok(values - before < 256, `${values - before} values came back for a token`);
    await decoder.dispose();
    await model.dispose();
    for (const id of [remote, local, offered]) {
        await gw.backend.removeResource(id);
    }
});
