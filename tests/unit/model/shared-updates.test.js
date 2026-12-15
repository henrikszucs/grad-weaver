// The model's side of a layer on several paths (share()) whose state a training step updates
// (src/model/build/updates.js; a BatchNormalization that trains): in a model with phases, the
// phase that trains the layer updates its averages by the paths its objectives run through; a
// checkpoint resumes bit for bit; on two resources the shares' averages are averaged per path;
// accumulated gradients leave the averages moving with every batch; and the files of the exports.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { assertClose, assertSameValues, compareWithInterpreter, CPU } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";
import { LEFT, moved, RIGHT, statistics, stepByHand, twoPathDataset, twoPaths, weightsOf } from "../../helpers/shared-norm-models.js";

const L = gw.layers;
const device = await CPU.module.createDevice({ "resource": "test-device" });
const NOISE = [0.5, -1, 2, 1, 1, 0, -2, 0.25, 1, 3, -1, -1];

class Fooling extends L.Layer {
    call([score], ops) {
        return ops.neg(ops.reduceMean(score, [1]));
    }
}

class Telling extends L.Layer {
    call(scores, ops) {
        return ops.reduceMean(scores.length === 1 ? ops.neg(scores[0]) : ops.sub(scores[1], scores[0]), [1]);
    }
}

// A generator and a critic that normalizes its input (a BatchNormalization shared by the real
// samples and the made ones). The critic's objective reads both scores, or with `critic`
// "real" only the real samples' (the generator's then has the made ones' alone); with `scores`
// the two scores are model outputs too.
function adversaries({ critic = "both", scores = false } = {}) {
    const noise = new L.Input({ "shape": [3] });
    const real = new L.Input({ "shape": [2] });
    const made = new L.Dense({ "units": 2, "name": "generator" }).connect(noise);
    const norm = new L.BatchNormalization({ "name": "criticNorm", "momentum": 0.9 });
    const judge = new L.Dense({ "units": 1, "name": "critic" });
    const ofReal = judge.connect(norm.connect(real));
    const ofMade = judge.share({ "name": "criticOfMade" }).connect(norm.share({ "name": "normOfMade" }).connect(made));
    return {
        "inputs": [noise, real],
        "outputs": scores ? [made, ofReal, ofMade] : [made],
        "phases": [
            { "name": "critic", "objectives": [new Telling().connect(...(critic === "both" ? [ofReal, ofMade] : [ofReal]))], "trains": (name) => name.startsWith("critic"), "optimizer": new gw.optimizers.RMSprop({ "learningRate": 0.01 }) },
            { "name": "generator", "objectives": [new Fooling().connect(ofMade)], "trains": (name) => name.startsWith("generator/"), "optimizer": new gw.optimizers.SGD({ "learningRate": 0.05 }) }
        ]
    };
}

const phaseFeeds = (built) => ({
    [built.inputNames[0]]: [NOISE, [4, 3]],
    [built.inputNames[1]]: [LEFT, [4, 2]],
    "optimizer:learningRate": [[0.1], [], "float64"],
    ...Object.fromEntries(built.parts.lossWeights.map((weight, position) => [`objective:weight:${position}`, [[weight], [], "float64"]]))
});

function phaseDataset() {
    const dataset = new gw.data.Dataset(async (index) => ({ "x": [new gw.data.Tensor(NOISE.slice(index * 3, index * 3 + 3), [3]), new gw.data.Tensor(LEFT.slice(index * 2, index * 2 + 2), [2])] }), { "batch": 2 });
    dataset.add(0, 1, 2, 3);
    return dataset;
}

function assertSameWeights(actual, expected, label) {
    assert.deepEqual(Object.keys(actual), Object.keys(expected), label);
    for (const name of Object.keys(expected)) {
        assertSameValues(actual[name], expected[name], `${label}: ${name}`);
    }
}

test("the phase that trains a shared BatchNormalization updates its averages, by the paths its objectives run through", () => {
    for (const critic of ["both", "real"]) {
        const built = buildModel(adversaries({ critic }));
        const [criticPhase, generatorPhase] = built.phases;
        const averages = ["criticNorm/movingMean", "criticNorm/movingVariance"];
        assert.deepEqual(built.parts.trainingAssigns.map((node) => node.attrs.variable), averages, critic);
        assert.deepEqual(criticPhase.train.assigns.map((node) => node.attrs.variable).filter((name) => averages.includes(name)), averages, critic);
        assert.ok(!generatorPhase.train.assigns.some((node) => averages.includes(node.attrs.variable)), critic);

        const feeds = Object.fromEntries(Object.entries(phaseFeeds(built)).map(([name, [values, shape, dtype]]) => [name, new Tensor(values, shape, dtype ? { dtype } : {})]));
        const store = new VariableStore(built.graph);
        const step = (fetches, assign) => run(built.graph, { feeds, fetches, "variables": store, assign }).map((tensor) => {
            const values = Array.from(tensor[VALUES]);
            tensor.dispose();
            return values;
        });
        // What the generator makes of the noise, before any step.
        const [made] = step([built.parts.outputs.training[0]], []);
        step(criticPhase.train.fetches, criticPhase.train.assigns);
        const real = statistics(LEFT);
        const drawn = statistics(made);
        // Real samples first (connected first), then the made ones, from the first's result; or
        // the real ones alone where the critic's objective does not read the made ones' score.
        const after = (start, name) => (critic === "both" ? moved(moved(start, real[name]), drawn[name]) : moved(start, real[name]));
        assertClose(Array.from(store.get(averages[0]).data), after([0, 0], "mean"), 1e-6);
        assertClose(Array.from(store.get(averages[1]).data), after([1, 1], "variance"), 1e-6);
        // The generator's step runs through the critic's second path, and leaves its averages.
        const before = averages.map((name) => Array.from(store.get(name).data));
        step(generatorPhase.train.fetches, generatorPhase.train.assigns);
        assert.deepEqual(averages.map((name) => Array.from(store.get(name).data)), before, critic);
        Object.values(feeds).forEach((tensor) => tensor.dispose());

        for (const phase of built.phases) {
            compareWithInterpreter(built.graph, phase.train, phaseFeeds(built), { "backend": CPU.name, device });
        }
        built.release();
    }
});

test("a shared layer's averages that the training phase's objectives never reach are not updated", () => {
    // The critic's averages belong to a phase whose objective reads the generator alone.
    const options = adversaries({ "scores": true });
    class Small extends L.Layer {
        call([made], ops) {
            return ops.reduceMean(ops.square(made), [1]);
        }
    }
    options.phases[0] = { "name": "critic", "objectives": [new Small().connect(options.outputs[0])], "trains": (name) => name.startsWith("criticNorm") || name === "generator/bias", "optimizer": new gw.optimizers.SGD() };
    options.phases[1].trains = (name) => name === "generator/kernel";
    const built = buildModel(options);
    assert.deepEqual(built.parts.trainingAssigns, []);
    built.release();
});

test("a checkpoint of a model with a shared BatchNormalization resumes bit for bit, with phases and without", async () => {
    const kinds = [
        { "options": () => twoPaths({ "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }) }), "dataset": () => twoPathDataset(2) },
        { "options": adversaries, "dataset": phaseDataset }
    ];
    for (const { options, dataset } of kinds) {
        const whole = await gw.model.create(options());
        await whole.fit(dataset(), { "epochs": 4 });
        const stopped = await gw.model.create(options());
        await stopped.fit(dataset(), { "epochs": 2 });
        const resumed = await gw.model.import(await exportBytes(stopped, { "optimizer": true }));
        assertSameWeights(await weightsOf(resumed), await weightsOf(stopped), "loaded");
        await resumed.fit(dataset(), { "epochs": 2 });
        const expected = await weightsOf(whole);
        assertSameWeights(await weightsOf(resumed), expected, "resumed");
        // The averages moved: eight batches of two updates each.
        const average = Object.keys(expected).find((name) => name.endsWith("/movingMean"));
        assert.notDeepEqual(expected[average], [0, 0]);
        await Promise.all([whole, stopped, resumed].map((model) => model.dispose()));
    }
});

test("on two resources each path's averages are those of the shares, averaged, and updated in order", async () => {
    const resources = await Promise.all([0, 1].map(() => gw.backend.addResource({ "backend": CPU.name })));
    const model = await gw.model.create({ ...twoPaths(), resources, "distribution": { "mode": "replicas", "shares": "equal" } });
    await model.fit(twoPathDataset(), { "epochs": 1 });
    // Each resource has two of the four samples: a path's statistics are the mean of the shares'.
    const shared = (values, name) => {
        const shares = [statistics(values.slice(0, 4))[name], statistics(values.slice(4))[name]];
        return shares[0].map((value, feature) => (value + shares[1][feature]) / 2);
    };
    const after = await weightsOf(model);
    assertClose(after["norm/movingMean"], moved(moved([0, 0], shared(LEFT, "mean")), shared(RIGHT, "mean")), 1e-6);
    assertClose(after["norm/movingVariance"], moved(moved([1, 1], shared(LEFT, "variance")), shared(RIGHT, "variance")), 1e-6);
    assert.notDeepEqual(after["norm/gamma"], [1, 1]);
    await model.dispose();
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});

test("with accumulated gradients the averages still move with every batch, twice each", async () => {
    const options = () => twoPaths({ "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1, "accumulationSteps": 2 }) });
    const built = buildModel(options());
    const assigned = built.train.assigns.map((node) => node.attrs.variable);
    assert.equal(new Set(assigned).size, assigned.length);
    built.release();

    const model = await gw.model.create(options());
    await model.fit(twoPathDataset(2), { "epochs": 1 });
    const after = await weightsOf(model);
    const first = stepByHand({ "paths": [LEFT.slice(0, 4), RIGHT.slice(0, 4)], "targets": [0, 0, 0, 0] });
    const second = stepByHand({ "paths": [LEFT.slice(4), RIGHT.slice(4)], "targets": [0, 0, 0, 0], "mean": first.movingMean, "variance": first.movingVariance });
    assertClose(after["norm/movingMean"], second.movingMean, 1e-6);
    assertClose(after["norm/movingVariance"], second.movingVariance, 1e-6);
    assert.notDeepEqual(after["norm/gamma"], [1, 1], "one update of the two batches' gradients");
    await model.dispose();
});

test("a model with a shared BatchNormalization that trains is written by every export", async () => {
    const model = await gw.model.create(twoPaths());
    await model.fit(twoPathDataset(), { "epochs": 1 });
    for (const format of ["keras", "tfjs", "onnx", "pytorch"]) {
        const files = new Set();
        await model.export((chunk, file) => files.add(file), { format });
        assert.ok(files.size > 0, format);
    }
    await model.dispose();
});
