// The notes kept with a model itself (model/notes.js): what an import has to tell of how it made the
// model, without a resource, listed by diagnostics() on every resource beside the compiler's, warnings
// first. They follow the model into a precision plan's, and are not saved in a file.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { checkCompile, resourcesOf } from "../../../src/model/compile.js";
import { modelFrom } from "../../../src/model/index.js";
import { keepNote } from "../../../src/model/notes.js";
import { exportBytes } from "../../helpers/models.js";

const L = gw.layers;

const NOTES = [
    { "level": "info", "code": "test-converted", "message": "A layer was converted.", "layers": ["hidden"] },
    { "level": "warning", "code": "test-changed", "message": "A dtype was changed.", "dtype": "float16" }
];

// A model whose build kept NOTES, as an importer keeps its notes, on `resources`.
async function noted(resources = undefined, compile = undefined) {
    const input = new L.Input({ "shape": [2] });
    const output = new L.Dense({ "units": 2, "name": "out" }).connect(new L.Dense({ "units": 3, "name": "hidden" }).connect(input));
    // On several resources, its training step is split, as create() builds it for them.
    const built = buildModel({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD() }, { "parallel": (resources?.length ?? 1) > 1 });
    NOTES.forEach((note) => keepNote(built, note));
    return modelFrom(built, await resourcesOf(resources, "a test"), checkCompile(compile));
}

const keptOf = (model, resource) => model.diagnostics(resource).filter((diagnostic) => diagnostic.code.startsWith("test-"));

test("diagnostics() lists the notes kept with a model on every resource, without one, warnings first", async () => {
    const resources = await Promise.all([0, 1].map(() => gw.backend.addResource({ "backend": "js" })));
    const model = await noted(resources);
    for (const resource of resources) {
        const kept = keptOf(model, resource);
        assert.deepEqual(kept.map(({ code }) => code), ["test-changed", "test-converted"]);
        assert.ok(kept.every((note) => !("resource" in note)), "about the model, not a resource");
        assert.deepEqual(kept[0], { "level": "warning", "code": "test-changed", "message": "A dtype was changed.", "dtype": "float16", "ops": [], "layers": [] });
    }
    const levels = model.diagnostics().map(({ level }) => level);
    assert.deepEqual(levels, [...levels].sort((a, b) => ["warning", "info"].indexOf(a) - ["warning", "info"].indexOf(b)), "warnings first");
    await model.dispose();
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});

test("the notes follow a model into its precision plans, and are not saved in a file", async () => {
    const model = await noted(undefined, { "precision": "float16" });
    assert.equal(keptOf(model).length, 2, "compile.precision keeps them");
    const planned = await gw.precision.apply(model, { "weights": { "hidden/kernel": "float16" } });
    assert.equal(keptOf(planned).length, 2, "gw.precision.apply() keeps them");
    const loaded = await gw.model.import(await exportBytes(model));
    assert.equal(keptOf(loaded).length, 0, "a file does not hold them");
    await Promise.all([model, planned, loaded].map((each) => each.dispose()));
});

test("a kept note has a level, a code and a message, and no resource", () => {
    const built = {};
    assert.throws(() => keepNote(built, { "level": "error", "code": "x", "message": "m" }), /a level \("warning" or "info"\), a code and a message/);
    assert.throws(() => keepNote(built, { "level": "info", "code": "", "message": "m" }), /a level/);
    assert.throws(() => keepNote(built, { "level": "info", "code": "x", "message": "m", "resource": "js_1" }), /about the model, and has no resource/);
    keepNote(built, { "level": "info", "code": "x", "message": "m" });
    assert.equal(built.notes.length, 1);
});
