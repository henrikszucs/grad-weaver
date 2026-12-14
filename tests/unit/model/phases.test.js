// A model with phases (model.create()'s `phases`, src/model/build/phases.js): several training
// steps in one graph, each with objectives, an optimizer and the variables it trains, run in
// turn on every batch. Two phases that share nothing train as two models do, bit for bit; a
// phase leaves another's variables alone though its objective passes through them; the steps
// agree with the interpreter; a checkpoint resumes; and what does not fit is refused by name.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { buildModel } from "../../../src/model/build/index.js";
import { assertSameValues, compareWithInterpreter, CPU } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";

const L = gw.layers;
const device = await CPU.module.createDevice({ "resource": "test-device" });

// The mean squared difference of two inputs, per sample: an objective.
class Difference extends L.Layer {
    call([a, b], ops) {
        return ops.reduceMean(ops.square(ops.sub(a, b)), [1]);
    }
}

// Two networks on one input, "a" and "b", each with an objective against the second input.
function twoNetworks(optimizers = [new gw.optimizers.SGD({ "learningRate": 0.1 }), new gw.optimizers.Adam({ "learningRate": 0.01 })]) {
    const x = new L.Input({ "shape": [3] });
    const wanted = new L.Input({ "shape": [2] });
    const a = new L.Dense({ "units": 2, "name": "a" }).connect(new L.Dense({ "units": 4, "activation": "tanh", "name": "aHidden" }).connect(x));
    const b = new L.Dense({ "units": 2, "name": "b" }).connect(x);
    return {
        "inputs": [x, wanted],
        "outputs": [a, b],
        "phases": [
            { "name": "first", "objectives": [new Difference().connect(a, wanted)], "trains": (name) => name.startsWith("a"), "optimizer": optimizers[0] },
            { "name": "second", "objectives": [new Difference().connect(b, wanted)], "trains": (name) => name.startsWith("b/"), "optimizer": optimizers[1] }
        ]
    };
}

const rows = [0, 1, 2, 3, 4, 5];
const xOf = (index) => [index / 4, 1, -index / 2];
const wantedOf = (index) => [Math.sin(index), -1 + index / 5];

// The samples for a model with phases (two inputs, no targets), or for one network alone.
function dataset(phased = true) {
    const samples = new gw.data.Dataset(async (index) => (phased
        ? { "x": [new gw.data.Tensor(xOf(index), [3]), new gw.data.Tensor(wantedOf(index), [2])] }
        : { "x": new gw.data.Tensor(xOf(index), [3]), "y": new gw.data.Tensor(wantedOf(index), [2]) }), { "batch": 3 });
    samples.add(...rows);
    return samples;
}

async function weightsOf(model, prefix = "") {
    const tensors = await model.getWeights();
    const values = {};
    for (const [name, tensor] of Object.entries(tensors)) {
        if (name.startsWith(prefix)) {
            values[name] = Array.from(await tensor.data());
        }
        tensor.dispose();
    }
    return values;
}

function assertSameWeights(actual, expected, label) {
    assert.deepEqual(Object.keys(actual), Object.keys(expected), label);
    for (const name of Object.keys(expected)) {
        assertSameValues(actual[name], expected[name], `${label}: ${name}`);
    }
}

test("two phases that share nothing train as two models do, bit for bit", async () => {
    const phased = await gw.model.create(twoNetworks());
    const logs = await phased.fit(dataset(), { "epochs": 3 });

    // The same two networks as models of their own, with the same layer names (so the same
    // starting weights), a loss in place of the objective.
    const alone = async (build, optimizer) => {
        const x = new L.Input({ "shape": [3] });
        const model = await gw.model.create({ "inputs": [x], "outputs": [build(x)], "losses": [new gw.losses.MeanSquaredError()], optimizer });
        return { model, "logs": await model.fit(dataset(false), { "epochs": 3 }) };
    };
    const first = await alone((x) => new L.Dense({ "units": 2, "name": "a" }).connect(new L.Dense({ "units": 4, "activation": "tanh", "name": "aHidden" }).connect(x)), new gw.optimizers.SGD({ "learningRate": 0.1 }));
    const second = await alone((x) => new L.Dense({ "units": 2, "name": "b" }).connect(x), new gw.optimizers.Adam({ "learningRate": 0.01 }));

    assertSameWeights(await weightsOf(phased, "a"), await weightsOf(first.model), "the first phase's network");
    assertSameWeights(await weightsOf(phased, "b/"), await weightsOf(second.model), "the second phase's network");
    // The logs hold one loss per objective, in the phases' order.
    logs.forEach((epoch, index) => {
        assertSameValues(epoch.losses.train, [first.logs[index].losses.train[0], second.logs[index].losses.train[0]], `epoch ${index}`);
    });
    const evaluated = await phased.evaluate(dataset());
    assertSameValues(evaluated.losses, [(await first.model.evaluate(dataset(false))).losses[0], (await second.model.evaluate(dataset(false))).losses[0]], "evaluate()");
    await Promise.all([phased, first.model, second.model].map((model) => model.dispose()));
});

// A generator and a critic: the generator's objective passes through the critic.
function adversaries({ critic = true } = {}) {
    const noise = new L.Input({ "shape": [3] });
    const real = new L.Input({ "shape": [2] });
    const made = new L.Dense({ "units": 2, "name": "generator" }).connect(noise);
    const judge = new L.Dense({ "units": 1, "name": "critic" });
    const ofReal = judge.connect(real);
    const ofMade = judge.share({ "name": "criticOfMade" }).connect(made);
    class Fooling extends L.Layer {
        call([score], ops) {
            return ops.neg(ops.reduceMean(score, [1]));
        }
    }
    class Telling extends L.Layer {
        call([realScore, madeScore], ops) {
            return ops.reduceMean(ops.sub(madeScore, realScore), [1]);
        }
    }
    const phases = [{ "name": "generator", "objectives": [new Fooling().connect(ofMade)], "trains": (name) => name.startsWith("generator/"), "optimizer": new gw.optimizers.SGD({ "learningRate": 0.05 }) }];
    if (critic) {
        phases.unshift({ "name": "critic", "objectives": [new Telling().connect(ofReal, ofMade)], "trains": (name) => name.startsWith("critic/"), "optimizer": new gw.optimizers.RMSprop({ "learningRate": 0.01 }) });
    }
    // Without its phase, the critic's score of the real sample is an output, so that the input is used.
    return { "inputs": [noise, real], "outputs": critic ? [made] : [made, ofReal], phases };
}

test("a phase trains its own variables alone, though its objective passes through another's", async () => {
    const model = await gw.model.create(adversaries({ "critic": false }));
    const before = await weightsOf(model);
    await model.fit(dataset(), { "epochs": 2 });
    const after = await weightsOf(model);
    assertSameWeights({ "critic/kernel": after["critic/kernel"], "critic/bias": after["critic/bias"] }, { "critic/kernel": before["critic/kernel"], "critic/bias": before["critic/bias"] }, "the critic, which no phase trains");
    assert.notDeepEqual(after["generator/kernel"], before["generator/kernel"], "the generator trains");
    await model.dispose();

    const both = await gw.model.create(adversaries());
    const start = await weightsOf(both);
    const [logs] = await both.fit(dataset(), { "epochs": 1 });
    const end = await weightsOf(both);
    assert.equal(logs.losses.train.length, 2);
    assert.notDeepEqual(end["critic/kernel"], start["critic/kernel"]);
    assert.notDeepEqual(end["generator/kernel"], start["generator/kernel"]);
    await both.dispose();
});

test("each phase's step agrees with the interpreter bit for bit, and each optimizer keeps a state of its own", () => {
    const built = buildModel(adversaries());
    assert.deepEqual(built.phases.map((phase) => phase.name), ["critic", "generator"]);
    const feeds = {
        [built.inputNames[0]]: [rows.flatMap(xOf), [6, 3]],
        [built.inputNames[1]]: [rows.flatMap(wantedOf), [6, 2]],
        "optimizer:learningRate": [[0.1], [], "float64"]
    };
    for (const phase of built.phases) {
        compareWithInterpreter(built.graph, phase.train, feeds, { "backend": CPU.name, device });
    }
    compareWithInterpreter(built.graph, built.evaluate, feeds, { "backend": CPU.name, device });
    const state = [...built.graph.variables.keys()].filter((name) => name.includes("phase:"));
    assert.ok(state.some((name) => name.startsWith("optimizer/phase:critic/")) && state.every((name) => /^optimizer\/phase:(critic|generator)\//.test(name)), state.join(", "));
    built.release();
});

test("a checkpoint of a model with phases resumes where it stopped, bit for bit", async () => {
    const whole = await gw.model.create(twoNetworks());
    await whole.fit(dataset(), { "epochs": 4 });

    const stopped = await gw.model.create(twoNetworks());
    await stopped.fit(dataset(), { "epochs": 2 });
    const bytes = await exportBytes(stopped, { "optimizer": true });
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true))));
    assert.equal(header.format, 3);
    assert.deepEqual(header.model.phases.map(({ name, losses }) => [name, losses]), [["first", [0]], ["second", [1]]]);
    assert.deepEqual(header.optimizers.map(({ type }) => type), ["sgd", "adam"]);
    const resumed = await gw.model.import(bytes);
    await resumed.fit(dataset(), { "epochs": 2 });
    assertSameWeights(await weightsOf(resumed), await weightsOf(whole), "resumed");

    // Without the optimizers' state it predicts as it did, and trains on from fresh state.
    const plain = await gw.model.import(await exportBytes(stopped));
    assertSameWeights(await weightsOf(plain), await weightsOf(stopped), "saved without a checkpoint");
    await plain.fit(dataset(), { "epochs": 1 });
    await assert.rejects(gw.model.import(bytes, { "optimizer": new gw.optimizers.SGD() }), /trains in phases/);
    await assert.rejects(gw.model.import(bytes, { "losses": [new gw.losses.MeanSquaredError(), new gw.losses.MeanSquaredError()] }), /trains in phases/);
    await Promise.all([whole, stopped, resumed, plain].map((model) => model.dispose()));
});

test("what does not fit a model with phases is refused by name", async () => {
    const refused = async (change, pattern) => {
        const options = twoNetworks();
        change(options);
        await assert.rejects(gw.model.create(options), pattern);
    };
    await refused((options) => {
        options.losses = [new gw.losses.MeanSquaredError()];
    }, /a model with "phases" takes no "losses"/);
    await refused((options) => {
        options.optimizer = new gw.optimizers.SGD();
        options.metrics = [];
    }, /takes no "metrics", "optimizer"/);
    await refused((options) => {
        options.phases[1].name = "first";
    }, /phase 1 needs a "name" of its own/);
    await refused((options) => {
        options.phases[1].trains = () => true;
    }, /variable "a\w*\/\w+" is trained by the phases "first" and "second"/);
    await refused((options) => {
        options.phases[1].trains = (name) => name.startsWith("a/");
        options.phases[0].trains = (name) => name.startsWith("aHidden/");
    }, /Phase "second" trains nothing/);
    await refused((options) => {
        options.phases[0].objectives = [];
    }, /"objectives" of phase "first" must be a non-empty array/);
    await refused((options) => {
        options.phases[0].objectiveWeights = [1, 2];
    }, /"objectiveWeights" of phase "first" need one number per objective \(1\)/);
    await refused((options) => {
        options.phases[0].optimizer = new gw.optimizers.SGD({ "accumulationSteps": 2 });
    }, /cannot accumulate gradients yet/);
    await refused((options) => {
        options.phases[0].every = 2;
    }, /Phase 0 of model\.create\(\)/);
    await refused((options) => {
        options.phases[0].objectives = [new L.Activation({ "activation": (x, ops) => ops.greater(x, 0) }).connect(options.outputs[0])];
    }, /An objective of phase "first" must be floats with the batch dimension first/);
    const resources = await Promise.all([0, 1].map(() => gw.backend.addResource({ "backend": "js" })));
    await assert.rejects(gw.model.create({ ...twoNetworks(), resources }), /a model with "phases" runs on one resource of this instance for now/);
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});
