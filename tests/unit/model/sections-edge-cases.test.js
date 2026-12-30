// Bugs found in models in sections, each with its test: with microbatches, the optimizer's state of a
// section's weights went to the first section, and every part's gradients went through the host to
// be averaged there (2026-12-16, found beside PyTorch's pipeline by tests/bench/distributed/distributed-compare.mjs);
// the parts now add their gradients up on their sections, which a batch that failed midway must not
// leave half added. In generation, what stayed on a section was freed by the graph input it was
// for, so that a decoder's step freed another decoder's states, and a decoder's last states stayed
// after it, its model and its resources were gone (2026-12-30, found by reorder()'s tests): each
// value is now freed by its own stand-in.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { trainInParts } from "../../../src/model/distribution/sections/microbatches.js";
import { placeNodes } from "../../../src/model/distribution/sections/place.js";
import { generationModel, TOKENS } from "../../helpers/generation-models.js";
import { linkedChannels } from "../../helpers/links.js";
import { arrayDataset } from "../../helpers/models.js";

const L = gw.layers;

// A chain of Dense layers named `names`, each `units` wide but the last (2), from 8 inputs.
function chain(names, units) {
    const input = new L.Input({ "name": "in", "shape": [8] });
    let last = input;
    names.forEach((name, index) => {
        last = new L.Dense({ name, "units": index === names.length - 1 ? 2 : units, "activation": index === names.length - 1 ? null : "tanh", "kernelInitializer": new gw.initializers.GlorotUniform({ "seed": index + 1 }) }).connect(last);
    });
    return { input, "output": last };
}

const samples = (count) => Array.from({ "length": count }, (_, index) => ({ "x": Array.from({ "length": 8 }, (_, at) => Math.sin(index * 0.7 + at)), "y": [Math.cos(index), Math.sin(index * 0.3)] }));

test("in sections, the optimizer's state of a weight and its sum of gradients stay on the weight's section, with microbatches too", () => {
    for (const parallel of [false, true, { "inParts": true }]) {
        const { input, output } = chain(["a", "b", "c", "d"], 8);
        const built = buildModel({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() }, { parallel });
        const { owners } = placeNodes(built.graph, new Map([["a", 0], ["b", 0], ["c", 1], ["d", 1]]));
        const state = [...owners.keys()].filter((name) => /^optimizer\/[a-d]\//.test(name));
        assert.ok(state.length >= 16, `${state.length} variables of the optimizer's state`);
        for (const name of state) {
            const weight = name.split("/").slice(1, 3).join("/");
            assert.equal(owners.get(name), owners.get(weight), `${name} beside ${weight}, built ${JSON.stringify(parallel)}`);
        }
        if (parallel?.inParts) {
            assert.ok(state.some((name) => name.endsWith("/gradientSum")), "in parts, sums of gradients");
        }
        built.release();
    }
});

test("in parts, a section on another instance is sent the parts' values, not its weights' gradients, and trains as one resource does", async () => {
    const { ends, counted } = linkedChannels(gw, { "bandwidth": Infinity, "latency": 0 });
    const offered = await gw.backend.addResource({ "backend": "js" });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    const local = await gw.backend.addResource({ "backend": "js" });
    const create = (resources, distribution) => {
        const { input, output } = chain(["first", "big", "out"], 256);
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), resources, ...(distribution ? { distribution } : {}) });
    };
    const data = arrayDataset(samples(32), { "batch": 16 });
    const whole = await create([local]);
    await whole.fit(data, { "epochs": 3 });
    const model = await create([local, remote], { "mode": "sections", "layers": { "first": local, "big": remote, "out": remote }, "microbatches": 4 });
    await model.fit(data, { "epochs": 2 });
    counted.forEach((each) => Object.assign(each, { "bytes": 0, "messages": 0 }));
    await model.fit(data, { "epochs": 1 });
    // The other instance holds 256 * 256 + 256 + 256 * 2 + 2 weights: a step that brought its four
    // parts' gradients to the host received 4 * 4 * 66,306 bytes, more than a megabyte.
    const perStep = counted.map((each) => each.bytes / 2);
    assert.ok(perStep[1] < 66306 * 4 / 4, `${perStep[1]} bytes received a step`);
    assert.ok(perStep[0] < 66306 * 4 / 4, `${perStep[0]} bytes sent a step`);
    const probe = new gw.data.Tensor(samples(4).flatMap((sample) => sample.x), [4, 8]);
    const [expected, actual] = await Promise.all([whole, model].map(async (each) => [...await (await each.predict(probe)).data()]));
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 1e-4, `${value} against ${expected[index]}`));
    probe.dispose();
    await Promise.all([whole, model].map((each) => each.dispose()));
    await gw.backend.removeResource(remote);
    await Promise.all([local, offered].map((id) => gw.backend.removeResource(id)));
});

test("in parts, the sums of gradients of a batch that failed midway are set to zero before the next batch adds to them", async () => {
    const tensor = (values, shape) => new gw.data.Tensor(Float32Array.from(values), shape);
    const built = { "inputNames": ["x"], "targetNames": ["y"], "sampleWeight": null, "graph": { "inputs": new Map() } };
    const split = { "inParts": true, "losses": 1, "divisors": null, "divisorInputs": [], "trained": [{ "variable": "w", "input": "gradient:w" }], "assigned": [] };
    built.split = split;
    const calls = [];
    let failing = true;
    const run = async (name, feeds) => {
        calls.push(name);
        if (name === "gradients" && failing && calls.filter((each) => each === "gradients").length === 2) {
            throw new Error("a part failed");
        }
        return name === "gradients" ? [tensor([1], [])] : [];
    };
    const batch = () => ({ "size": 4, "x": [tensor([1, 2, 3, 4], [4, 1])], "y": [tensor([0, 0, 0, 0], [4, 1])], "weights": [] });
    const stale = new Set();
    await assert.rejects(trainInParts(run, built, batch(), [], { "parts": 2, "step": 0, "learningRate": 0.1, stale }), /a part failed/);
    assert.deepEqual([...stale], [""]);
    failing = false;
    calls.length = 0;
    const sums = await trainInParts(run, built, batch(), [], { "parts": 2, "step": 1, "learningRate": 0.1, stale });
    assert.deepEqual(sums, [2]);
    assert.deepEqual(calls, ["reset", "gradients", "gradients", "update"]);
    calls.length = 0;
    await trainInParts(run, built, batch(), [], { "parts": 2, "step": 2, "learningRate": 0.1, stale });
    assert.deepEqual(calls, ["gradients", "gradients", "update"]);
});

// A fixed bug: with every layer placed by "distribution.layers", sections that do not fit were
// not refused: create() resolved, and the first step ran out of memory.
test("sections placed by hand that do not fit on their resources are refused by create()", async () => {
    const resources = [await gw.backend.addResource({ "backend": "js", "memory": "64KB" }), await gw.backend.addResource({ "backend": "js", "memory": "64KB" })];
    const input = new L.Input({ "shape": [100] });
    const hidden = new L.Dense({ "units": 1000, "name": "hidden" }).connect(input);
    await assert.rejects(gw.model.create({
        "inputs": [input], "outputs": [new L.Dense({ "units": 1, "name": "out" }).connect(hidden)],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), resources,
        "distribution": { "mode": "sections", "batch": 4, "layers": { "hidden": resources[0], "out": resources[1] } }
    }), /does not fit on its resources in the sections that "distribution.layers" gives: the section on "[^"]+" needs/);
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});

test("decoders of one model in sections take turns, and what stayed on the sections goes with each decoder", async () => {
    const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "js" })];
    const { tensors } = gw.memory();
    // Two decoders fed in turns, then each alone: the same scores.
    const scores = async (model, together) => {
        const decoders = [model.decoder(), model.decoder()];
        const all = [[], []];
        const feed = async (index, at) => {
            const result = await decoders[index].feed(TOKENS.map((tokens) => [tokens[at + index]]));
            all[index].push(Array.from(await result.data()));
            result.dispose();
        };
        for (const order of together ? [[0, 1]] : [[0], [1]]) {
            for (let at = 0; at < 4; at++) {
                for (const index of order) {
                    await feed(index, at);
                }
            }
        }
        for (const decoder of decoders) {
            await decoder.dispose();
        }
        return all;
    };
    const model = await generationModel("attention", { "resources": ids, "distribution": { "mode": "sections", "layers": { "embedding": ids[0], "positions": ids[0], "attention": ids[1] } } });
    assert.deepEqual(await scores(model, true), await scores(model, false));
    // Their states went with them, not with the model.
    assert.equal(gw.memory().tensors - tensors, 0, "tensors left after the decoders");
    // A decoder's states that it still holds go with the model: of it, only its empty stand-ins are left.
    const decoder = model.decoder();
    (await decoder.feed(TOKENS.map((tokens) => tokens.slice(0, 3)))).dispose();
    await model.dispose();
    assert.equal(gw.memory().tensors - tensors, 2, "the attention's keys and values, as stand-ins");
    assert.equal(gw.memory().bytes[ids[1]] ?? 0, 0, "bytes left on the attention's section");
    await decoder.dispose();
    assert.equal(gw.memory().tensors, tensors, "tensors left after the decoder");
    for (const id of ids) {
        await gw.backend.removeResource(id);
    }
});
