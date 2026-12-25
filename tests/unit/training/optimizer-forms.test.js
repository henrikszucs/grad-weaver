// The forms of the optimizers, outside a model (optimizer-steps.js): form "keras" emitting the
// update graphs it did before form "pytorch" came, the defaults of each form, the options of form
// "pytorch" alone and what each form refuses, the settings of form "pytorch" through a file and
// back, SGD's buffer with dampening (the first update takes the gradient whole), and the weight
// decay of form "pytorch" added to the gradient (but AdamW's). The rules beside torch.optim's
// own are in tests/reference/pytorch-optimizers.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { optimizerFromSettings, optimizerSettings } from "../../../src/optimizers/index.js";
import { assertClose, assertSameValues } from "../../helpers/helpers.js";
import { updateHash, updatesOf } from "../../helpers/optimizer-steps.js";

const { SGD, RMSprop, Adagrad, Adadelta, Adam, AdamW, Adamax, Nadam, Lion } = gw.optimizers;

test("form \"keras\" emits the update graphs it did before there was a form \"pytorch\"", () => {
    // Pinned with the optimizers of d00d1f13: a model trained before trains as it did, and its
    // checkpoints resume. A change to how graphs are serialized changes the hashes too.
    const pinned = [
        [new SGD(), "a29be1e8011636ed"],
        [new SGD({ "momentum": 0.9 }), "888b58fd0f89755c"],
        [new SGD({ "momentum": 0.9, "nesterov": true, "weightDecay": 0.1, "excludeFromWeightDecay": ["bias"] }), "7cabb11b40388a00"],
        [new RMSprop(), "4a4892de2d768353"],
        [new RMSprop({ "momentum": 0.5, "centered": true }), "0a330acce746e7cb"],
        [new Adagrad(), "8b3548946f799b9d"],
        [new Adadelta(), "dc32c0504f62f6e3"],
        [new Adam({ "amsgrad": true, "clipNorm": 1, "clipValue": 0.5 }), "8a8511b60bcde65b"],
        [new Adamax(), "b0610c71a0256464"],
        [new Nadam(), "fc486bd505d930e6"],
        [new Nadam({ "weightDecay": 0.1 }), "707a819092f05fa7"],
        [new Lion(), "e6d06b15bd9cb748"],
        [new Adam({ "ema": { "decay": 0.99 }, "accumulationSteps": 2 }), "2dc420df6bddf966"]
    ];
    for (const [optimizer, hash] of pinned) {
        assert.equal(updateHash(optimizer), hash, JSON.stringify(optimizerSettings(optimizer)));
    }
    // Named or not, the form is the same graph.
    assert.equal(updateHash(new Nadam({ "form": "keras", "momentumDecay": 1 })), "fc486bd505d930e6");
});

test("form \"pytorch\" takes torch.optim's defaults, form \"keras\" Keras's", () => {
    const pytorch = (type, options = {}) => new type({ ...options, "form": "pytorch" });
    const expect = (optimizer, values) => {
        for (const [name, value] of Object.entries(values)) {
            assert.equal(optimizer[name], value, `${optimizer.constructor.className}'s ${name} in form "${optimizer.form}"`);
        }
    };
    expect(new SGD(), { "form": "keras", "learningRate": 0.01, "dampening": 0 });
    expect(pytorch(SGD), { "learningRate": 0.001, "dampening": 0, "weightDecay": 0 });
    expect(pytorch(RMSprop), { "learningRate": 0.01, "rho": 0.99, "epsilon": 1e-8 });
    expect(pytorch(Adagrad), { "learningRate": 0.01, "initialAccumulatorValue": 0, "epsilon": 1e-10, "learningRateDecay": 0 });
    expect(new Adagrad(), { "initialAccumulatorValue": 0.1, "epsilon": 1e-7, "learningRateDecay": 0 });
    expect(pytorch(Adadelta), { "learningRate": 1, "rho": 0.9, "epsilon": 1e-6 });
    expect(pytorch(Adam), { "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0 });
    expect(pytorch(AdamW), { "learningRate": 0.001, "epsilon": 1e-8, "weightDecay": 0.01 });
    expect(new AdamW(), { "epsilon": 1e-7, "weightDecay": 0.004 });
    expect(pytorch(Adamax), { "learningRate": 0.002, "epsilon": 1e-8 });
    expect(pytorch(Nadam), { "learningRate": 0.002, "epsilon": 1e-8, "momentumDecay": 0.004 });
    expect(new Nadam(), { "learningRate": 0.001, "epsilon": 1e-7, "momentumDecay": 1 });
    // What is given is kept in either form.
    expect(pytorch(Adam, { "learningRate": 0.1, "epsilon": 1e-3 }), { "learningRate": 0.1, "epsilon": 1e-3 });
});

test("the form and the options of form \"pytorch\" alone are checked", () => {
    for (const form of ["torch", "Keras", 1, null]) {
        assert.throws(() => new Adam({ form }), (error) => error instanceof TypeError && /"form" must be "keras" .* or "pytorch"/.test(error.message), String(form));
    }
    assert.throws(() => new Lion({ "form": "pytorch" }), /Lion has no form "pytorch": torch.optim has no Lion/);
    assert.throws(() => new SGD({ "momentum": 0.9, "dampening": 0.1 }), /"dampening" is an option of form "pytorch" \(torch.optim's\), which SGD of form "keras" does not take/);
    assert.throws(() => new SGD({ "form": "pytorch", "momentum": 0.9, "dampening": 2 }), /"dampening" must be from 0 to 1/);
    for (const options of [{ "momentum": 0.9, "dampening": 0.1 }, { "momentum": 0 }]) {
        assert.throws(() => new SGD({ ...options, "nesterov": true, "form": "pytorch" }), /Nesterov's momentum needs a momentum above 0 and no dampening/, JSON.stringify(options));
    }
    // Keras's SGD takes Nesterov's without a momentum, as plain gradient descent.
    assert.equal(new SGD({ "nesterov": true }).nesterov, true);
    assert.throws(() => new Adagrad({ "learningRateDecay": -1 }), /"learningRateDecay" must be a non-negative number/);
    assert.throws(() => new Nadam({ "momentumDecay": 0 }), /"momentumDecay" must be a positive number/);
});

test("the settings of form \"pytorch\" name it, and recreate the optimizer through a file", () => {
    const cases = [
        [new SGD({ "form": "pytorch", "momentum": 0.9, "dampening": 0.1 }), { "type": "sgd", "form": "pytorch", "learningRate": 0.001, "momentum": 0.9, "nesterov": false, "dampening": 0.1 }],
        [new AdamW({ "form": "pytorch" }), { "type": "adamw", "form": "pytorch", "learningRate": 0.001, "weightDecay": 0.01, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8 }],
        [new Adam({ "form": "pytorch" }), { "type": "adam", "form": "pytorch", "learningRate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8 }],
        [new Nadam({ "form": "pytorch" }), { "type": "nadam", "form": "pytorch", "learningRate": 0.002, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "momentumDecay": 0.004 }],
        [new Adagrad({ "learningRateDecay": 0.5 }), { "type": "adagrad", "learningRate": 0.001, "initialAccumulatorValue": 0.1, "epsilon": 1e-7, "learningRateDecay": 0.5 }],
        // Form "keras" is left out, as every default is.
        [new Nadam({ "form": "keras" }), { "type": "nadam", "learningRate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-7 }]
    ];
    for (const [optimizer, expected] of cases) {
        const settings = optimizerSettings(optimizer);
        assert.deepEqual(settings, expected);
        const again = optimizerFromSettings(JSON.parse(JSON.stringify(settings)));
        assert.equal(again.constructor, optimizer.constructor);
        assert.equal(again.form, optimizer.form);
        assert.deepEqual(optimizerSettings(again), settings);
        assert.equal(updateHash(again), updateHash(optimizer));
    }
});

test("SGD of form \"pytorch\" keeps a buffer without the learning rate, whose first update takes the gradient whole", async () => {
    // Numbers that float32 holds exactly, so that the steps are computed here exactly too.
    const variable = { "name": "w", "shape": [2], "values": [1, -2] };
    const steps = [[[1, 2]], [[2, -4]], [[0, 1]]].map((gradients, index) => ({ gradients, "learningRate": [0.25, 0.5, 0.25][index] }));
    const after = await updatesOf(new SGD({ "form": "pytorch", "momentum": 0.5, "dampening": 0.5 }), [variable], steps);
    // b = g on the first update, then b = 0.5 * b + 0.5 * g; w -= learningRate * b.
    const buffers = [[1, 2], [1.5, -1], [0.75, 0]];
    const weights = [[0.75, -2.5], [0, -2], [-0.1875, -2]];
    after.forEach((values, step) => {
        assertSameValues(values.get("optimizer/w/b"), buffers[step], `buffer after step ${step}`);
        assertSameValues(values.get("w"), weights[step], `weight after step ${step}`);
    });
    assert.deepEqual(after[2].get("optimizer/step"), [3]);
    // Without dampening a buffer of zeros starts as the gradient, and no count is kept.
    const undamped = await updatesOf(new SGD({ "form": "pytorch", "momentum": 0.5 }), [variable], steps.slice(0, 1));
    assertSameValues(undamped[0].get("optimizer/w/b"), [1, 2], "the undamped buffer");
    assert.equal(undamped[0].has("optimizer/step"), false);
});

test("the weight decay of form \"pytorch\" goes into the gradient, but AdamW's, which decays the weight", async () => {
    // Zero gradients: only the decay moves a weight. Adam's averages normalize the decay's
    // gradient, so that a weight moves by about the learning rate, however small the decay;
    // the variable that excludeFromWeightDecay names does not move.
    const variables = [{ "name": "dense/kernel", "shape": [2], "values": [1, -2] }, { "name": "dense/bias", "shape": [1], "values": [0.5] }];
    const steps = [{ "gradients": [[0, 0], [0]], "learningRate": 0.01 }];
    const coupled = await updatesOf(new Adam({ "form": "pytorch", "weightDecay": 0.1, "excludeFromWeightDecay": ["bias"] }), variables, steps);
    assertClose(coupled[0].get("dense/kernel"), [0.99, -1.99], 1e-6);
    assertSameValues(coupled[0].get("dense/bias"), [0.5], "the bias left out");
    // SGD's decay in the gradient: w - learningRate * weightDecay * w, as the decoupled one.
    const sgd = await updatesOf(new SGD({ "form": "pytorch", "weightDecay": 0.1 }), variables, steps);
    assertClose(sgd[0].get("dense/kernel"), [0.999, -1.998], 1e-7);
    // AdamW's decay is decoupled in both forms, its default 0.01 in form "pytorch".
    const decoupled = await updatesOf(new AdamW({ "form": "pytorch" }), variables, steps);
    const factor = Math.fround(0.01 * 0.01);
    assertSameValues(decoupled[0].get("dense/kernel"), [1, -2].map((w) => Math.fround(w - Math.fround(w * factor))), "AdamW's kernel");
    assertSameValues(decoupled[0].get("dense/bias"), [0.5].map((w) => Math.fround(w - Math.fround(w * factor))), "AdamW's bias");
});
