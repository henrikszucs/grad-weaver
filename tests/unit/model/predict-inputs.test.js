// predict() takes the inputs its outputs depend on (src/model/predict-inputs.js): null in the
// place of any other, or the one tensor alone. A GAN's pictures need its noise, not the real
// images its objectives read. On one resource, on several every way, with master weights and
// averages; an input that is needed is refused by name where it is null.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { machine } from "../../helpers/machines.js";
import { assertSameValues } from "../../helpers/helpers.js";
import { adversaries, Difference, resourcesOf, samples, sgd, twoNetworks, wantedOf, xOf } from "./phase-models.js";

const L = gw.layers;
const ids = await resourcesOf(2);
const noise = () => new gw.data.Tensor([0, 1, 2, 3, 4].flatMap(xOf), [5, 3]);
const zeros = () => new gw.data.Tensor(new Float32Array(10), [5, 2]);

// What a model gives for the noise: with zeros for the real samples, with null, and alone.
async function threeWays(model, options = {}) {
    using z = noise();
    using unused = zeros();
    const results = [];
    for (const given of [[z, unused], [z, null], z]) {
        const output = await model.predict(given, options);
        assert.equal(Array.isArray(output), Array.isArray(given));
        const tensor = Array.isArray(output) ? output[0] : output;
        results.push(Array.from(await tensor.data()));
        tensor.dispose();
    }
    return results;
}

async function agrees(more, label, options = {}) {
    const model = await gw.model.create({ ...adversaries(), ...more });
    await model.fit(samples(), { "epochs": 1 });
    const [full, withNull, alone] = await threeWays(model, options);
    assertSameValues(withNull, full, `${label}: null`);
    assertSameValues(alone, full, `${label}: the tensor alone`);
    await model.dispose();
    return full;
}

test("predict() of a GAN takes the noise alone, as with zeros for the real samples, bit for bit", async () => {
    const one = await agrees({}, "one resource");
    assert.equal(one.length, 10);
    const averaged = adversaries();
    averaged.phases[1].optimizer = new gw.optimizers.SGD({ "learningRate": 0.05, "ema": { "decay": 0.9 } });
    const model = await gw.model.create(averaged);
    await model.fit(samples(), { "epochs": 2 });
    const [full, withNull, alone] = await threeWays(model, { "weights": "average" });
    assertSameValues(withNull, full, "averages: null");
    assertSameValues(alone, full, "averages: alone");
    assert.notDeepEqual(full, (await threeWays(model))[1]);
    await model.dispose();
});

test("on several resources: divided batches, rounds, sections (in parts too) and another instance", async () => {
    await agrees({ "resources": ids, "distribution": { "mode": "replicas", "syncEvery": 1 } }, "divided");
    await agrees({ "resources": ids, "distribution": { "mode": "replicas", "syncEvery": 2 } }, "rounds");
    const layers = { "generatorHidden": ids[0], "generator": ids[1], "critic": ids[1] };
    await agrees({ "resources": ids, "distribution": { "mode": "sections", layers } }, "sections");
    await agrees({ "resources": ids, "distribution": { "mode": "sections", layers, "microbatches": 2 } }, "sections in parts");
    const remote = await machine();
    try {
        await agrees({ "resources": [remote.id] }, "another instance");
        await agrees({ "resources": [ids[0], remote.id] }, "beside another instance");
    } finally {
        await remote.remove();
    }
});

// A dense layer without bias whose weights are kept in float16, with a master in float32.
class Narrow extends L.Layer {
    build([shape]) {
        this.weights = this.addVariable("weights", [shape.at(-1), 2], { "dtype": "float16", "initializer": new gw.initializers.HeNormal({ "seed": 4 }) });
    }

    call([x], ops) {
        return ops.cast(ops.matmul(ops.cast(x, "float16"), ops.read(this.weights)), "float32");
    }
}

// A network on "x" whose second output adds "side"; its objective reads "wanted".
function threeInputs(outputs, narrow = false) {
    const x = new L.Input({ "shape": [3], "name": "x" });
    const side = new L.Input({ "shape": [2], "name": "side" });
    const wanted = new L.Input({ "shape": [2], "name": "wanted" });
    const hidden = new L.Dense({ "units": 4, "activation": "tanh", "name": "hidden" }).connect(x);
    const out = (narrow ? new Narrow({ "name": "out" }) : new L.Dense({ "units": 2, "name": "out" })).connect(hidden);
    const joined = new L.Add({ "name": "joined" }).connect(out, side);
    const objective = new Difference().connect(joined, wanted);
    return { "inputs": [x, side, wanted], "outputs": outputs.map((name) => ({ out, joined })[name]), "phases": [{ "name": "all", "objectives": [objective], "trains": () => true, "optimizer": sgd() }] };
}

test("an input the outputs depend on is refused by name where it is null; master weights", async () => {
    using z = noise();
    using unused = zeros();
    const both = await gw.model.create(threeInputs(["out", "joined"]));
    await assert.rejects(both.predict([z, null, null]), /predict\(\): model input "side" \(position 1\) is null, but the outputs depend on it\./);
    await assert.rejects(both.predict(z), /predict\(\) needs 3 input tensor\(s\) as an array, but got one tensor: the outputs depend on the inputs "x", "side"\./);
    await assert.rejects(both.predict([z, unused]), /predict\(\) needs 3 input tensor\(s\), but got 2\. An input that the outputs do not depend on may be null\./);
    const [out, joined] = await both.predict([z, unused, null]);
    assertSameValues(await joined.data(), await out.data(), "zeros added");
    out.dispose();
    joined.dispose();
    await both.dispose();

    const model = await gw.model.create(threeInputs(["out"], true));
    const data = new gw.data.Dataset(async (index) => ({ "x": [xOf(index), wantedOf(index), wantedOf(index)].map((values) => new gw.data.Tensor(values, [values.length])) }), { "batch": 4 });
    data.add(0, 1, 2, 3);
    await model.fit(data, { "epochs": 1 });
    const seen = [];
    for (const weights of ["declared", "master"]) {
        const [full] = await model.predict([z, unused, unused], { weights });
        const [withNull] = await model.predict([z, null, null], { weights });
        const alone = await model.predict(z, { weights });
        assertSameValues(await withNull.data(), await full.data(), `${weights}: null`);
        assertSameValues(await alone.data(), await full.data(), `${weights}: alone`);
        seen.push(Array.from(await full.data()));
        [full, withNull, alone].forEach((tensor) => tensor.dispose());
    }
    assert.notDeepEqual(seen[0], seen[1]);
    await assert.rejects(model.predict([null, unused, unused]), /model input "x" \(position 0\) is null, but the outputs depend on it/);
    await model.dispose();
});

test("evaluate() and fit() still take every input", async () => {
    const model = await gw.model.create(twoNetworks());
    using z = noise();
    const [a, b] = await model.predict([z, null]);
    assert.deepEqual(a.shape, [5, 2]);
    assert.deepEqual(b.shape, [5, 2]);
    a.dispose();
    b.dispose();
    const short = new gw.data.Dataset(async (index) => ({ "x": new gw.data.Tensor(xOf(index), [3]) }), { "batch": 2 });
    short.add(0, 1);
    await assert.rejects(model.evaluate(short), /The model has 2 input\(s\).*but a sample has 1 "x"/);
    await assert.rejects(model.fit(short, { "epochs": 1 }), /The model has 2 input\(s\).*but a sample has 1 "x"/);
    await model.dispose();
});
