// The parts a batch of a model in sections is cut into with `microbatches: "auto"` (step 15 of the
// distribution plan, src/model/distribution/sections/parts.js): the plan's formula, the choice it
// makes, and a model that chooses its parts as its sections are planned.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { chooseParts, stepSeconds } from "../../../src/model/distribution/sections/parts.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

test("a step in M parts takes every stage once and the slowest M - 1 times more; the choice weighs the work against a round trip a part", () => {
    // Two sections of 1 s and 3 s a batch, 10 ms a part: in 4 parts, (0.26 + 0.76) + 3 * 0.76.
    assert.ok(Math.abs(stepSeconds([{ "seconds": 1, "overhead": 0.01 }, { "seconds": 3, "overhead": 0.01 }], 4) - 3.3) < 1e-9);
    // Two equal sections of 1 s, 10 ms a part: 1/M + 1.01 + 0.01 M, the least at M = 10.
    assert.equal(chooseParts([{ "seconds": 1, "overhead": 0.01 }, { "seconds": 1, "overhead": 0.01 }], 64), 10);
    // One section gains nothing by parts: s + M o.
    assert.equal(chooseParts([{ "seconds": 1, "overhead": 0.01 }], 64), 1);
    // Without a cost a part, as many as the batch allows, at most 64.
    assert.equal(chooseParts([{ "seconds": 1, "overhead": 0 }, { "seconds": 1, "overhead": 0 }], 16), 16);
    assert.equal(chooseParts([{ "seconds": 1, "overhead": 0 }, { "seconds": 1, "overhead": 0 }], 1000), 64);
    // Where a part's round trip outweighs the work, one part.
    assert.equal(chooseParts([{ "seconds": 0.001, "overhead": 0.05 }, { "seconds": 0.001, "overhead": 0.05 }], 64), 1);
});

test("a model with microbatches \"auto\" chooses its parts as its sections are planned, and trains with them", async () => {
    const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "wasm" })];
    const input = new gw.layers.Input({ "name": "in", "shape": [8] });
    let last = input;
    for (const name of ["first", "second", "third"]) {
        last = new gw.layers.Dense({ name, "units": 128, "activation": "tanh" }).connect(last);
    }
    const model = await gw.model.create({
        "inputs": [input], "outputs": [new gw.layers.Dense({ "name": "out", "units": 2 }).connect(last)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "resources": ids,
        "distribution": { "mode": "sections", "layers": { "first": ids[0], "second": ids[0], "third": ids[1], "out": ids[1] }, "microbatches": "auto" }
    });
    const parts = model.distribution().resources.map((each) => each.microbatches);
    assert.ok(parts.every((count) => Number.isInteger(count) && count >= 1 && count <= 32 && count === parts[0]), JSON.stringify(parts));
    const data = arrayDataset(waveSamples(64), { "batch": 16 });
    const before = (await model.evaluate(data)).losses[0];
    await model.fit(data, { "epochs": 5 });
    assert.ok((await model.evaluate(data)).losses[0] < before, "it learns");
    await model.dispose();
    for (const id of ids) {
        await gw.backend.removeResource(id);
    }
});
