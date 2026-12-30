// Rows of a decoder moved (decoder.reorder(), step 3 of docs/plans/done/2026-12-30-beam-search.md): a
// decoder whose rows are moved goes on bit for bit as one fed those rows' sequences from the
// start, for every kind of state (attention's keys and values, grouped and rotary attention,
// recurrent layers), after a prompt at once or token by token, across a full context's restart,
// with a translator's held inputs and values held, and in sections; what it refuses.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { generationModel, movedScores, TOKENS } from "../../helpers/generation-models.js";
import { linkedChannels } from "../../helpers/links.js";
import { SOURCES, TARGETS, translatorModel } from "../../helpers/translator-models.js";

// feed()'s options with the translator's first steps: the sources of `rows`.
const heldSources = (rows) => ({ "inputs": [rows.map((row) => SOURCES[row]), null] });

for (const kind of ["attention", "grouped", "rotary", "recurrent", "mixed"]) {
    test(`a ${kind} model's decoder with its rows moved goes on as one fed those rows from the start`, async () => {
        const { tensors } = gw.memory();
        const model = await generationModel(kind);
        for (const [rows, atOnce] of [[[1, 0, 1], true], [[1, 1, 0, 0], false], [[1], true], [[1, 0], false]]) {
            const { moved, fresh } = await movedScores(model, { rows, "before": 3, "after": 6, atOnce });
            assert.equal(moved.length, 3);
            assert.deepEqual(moved, fresh, `rows ${rows}, ${atOnce ? "a prompt at once" : "token by token"}`);
        }
        await model.dispose();
        assert.equal(gw.memory().tensors, tensors, "tensors left behind");
    });
}

test("a full context starts again from the last half of the moved rows' steps", async () => {
    const model = await generationModel("attention");
    // Past the context of 8: at the ninth step the states start again from the last four.
    const sequences = TOKENS.map((tokens) => [...tokens, 5, 3]);
    const { moved, fresh } = await movedScores(model, { "rows": [1, 0, 0], "before": 5, "after": 10, sequences });
    assert.equal(moved.length, 5);
    assert.deepEqual(moved, fresh);
    await model.dispose();
});

test("a translator's held inputs and the values held move with the rows", async () => {
    const { tensors } = gw.memory();
    const model = await translatorModel();
    for (const atOnce of [true, false]) {
        const { moved, fresh } = await movedScores(model, { "rows": [1, 1, 0], "before": 3, "after": 6, atOnce, "sequences": TARGETS, "held": heldSources });
        assert.deepEqual(moved, fresh, atOnce ? "a prompt at once" : "token by token");
    }
    // Past the context: the restart's prompt takes the moved sources.
    const sequences = TARGETS.map((tokens) => [...tokens, 3, 2]);
    const { moved, fresh } = await movedScores(model, { "rows": [1, 0], "before": 5, "after": 10, sequences, "held": heldSources });
    assert.deepEqual(moved, fresh, "once the context is full");
    await model.dispose();
    assert.equal(gw.memory().tensors, tensors, "tensors left behind");
});

test("in sections, the states move on the sections where they stay", async () => {
    const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "wasm" })];
    const { tensors } = gw.memory();
    const model = await generationModel("attention", { "resources": ids, "distribution": { "mode": "sections", "layers": { "embedding": ids[0], "positions": ids[0], "attention": ids[1] } } });
    for (const atOnce of [true, false]) {
        const { moved, fresh } = await movedScores(model, { "rows": [1, 0, 1], "before": 3, "after": 6, atOnce });
        assert.deepEqual(moved, fresh, atOnce ? "a prompt at once" : "token by token");
    }
    // The last states stay on their sections until a step replaces them, or the model goes.
    await model.dispose();
    assert.equal(gw.memory().tensors, tensors, "tensors left behind");
    // The encoder on the first section, the decoder on the second.
    const encoder = ["source_mask", "source_embedding", "source_positions", "encoder", "encoded_sum", "encoded", "encoder_ff", "memory_sum", "memory"];
    const probe = await translatorModel({ "resources": [ids[0]], "distribution": "sections" });
    const layers = probe.distribution().resources[0].layers;
    await probe.dispose();
    const translator = await translatorModel({ "resources": ids, "distribution": { "mode": "sections", "layers": Object.fromEntries(layers.map((name) => [name, ids[encoder.includes(name) ? 0 : 1]])) } });
    const { moved, fresh } = await movedScores(translator, { "rows": [1, 1, 0], "before": 3, "after": 6, "atOnce": true, "sequences": TARGETS, "held": heldSources });
    assert.deepEqual(moved, fresh, "the translator");
    await translator.dispose();
    for (const id of ids) {
        await gw.backend.removeResource(id);
    }
});

test("reorder() refuses rows that are not the batch's, before a feed, and states on another instance", async () => {
    const model = await generationModel("attention");
    const decoder = model.decoder();
    await assert.rejects(decoder.reorder([0]), /feed something first/);
    (await decoder.feed(TOKENS.map((tokens) => tokens.slice(0, 2)))).dispose();
    for (const rows of [[], [2], [0.5], [-1], "01", null, [0, Number.NaN]]) {
        await assert.rejects(decoder.reorder(rows), { "name": "RangeError", "message": /integers from 0 to 1, for the 2 sequence/ });
    }
    // Rows in their order move nothing; the batch becomes the number of rows.
    await decoder.reorder(new Int32Array([0, 1]));
    await decoder.reorder([0, 0, 1]);
    await assert.rejects(decoder.feed(TOKENS.map((tokens) => [tokens[2]])), /fed 3 sequence\(s\)/);
    (await decoder.feed([[1], [2], [3]])).dispose();
    assert.equal(decoder.position, 3);
    await decoder.dispose();
    await assert.rejects(decoder.reorder([0]), /disposed/);
    await model.dispose();

    // The attention layer, and so its keys and values, on another instance.
    const { ends } = linkedChannels(gw, { "bandwidth": Infinity, "latency": 0 });
    const offered = await gw.backend.addResource({ "backend": "js" });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const local = await gw.backend.addResource({ "backend": "js" });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    const sections = await generationModel("attention", { "resources": [local, remote], "distribution": { "mode": "sections", "layers": { "embedding": local, "positions": local, "attention": remote } } });
    const remoteDecoder = sections.decoder();
    (await remoteDecoder.feed(TOKENS.map((tokens) => [tokens[0]]))).dispose();
    await assert.rejects(remoteDecoder.reorder([1, 0]), { "name": "TypeError", "message": /stay on another instance/ });
    // Nothing moved: it goes on.
    (await remoteDecoder.feed(TOKENS.map((tokens) => [tokens[1]]))).dispose();
    await remoteDecoder.dispose();
    await sections.dispose();
    for (const id of [remote, local, offered]) {
        await gw.backend.removeResource(id);
    }
});
