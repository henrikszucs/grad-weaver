// Each built-in optimizer's rule against a loop in doubles written here from Keras's, step after
// step over given gradients, among them zeros, a change of sign and a NaN: its weights and its
// state, in float64 and float32, in the interpreter and compiled (optimizer-steps.js); and the
// options of each, the state it keeps and its settings. Adam's rule: optimizer-rules.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { optimizerFromSettings, optimizerSettings } from "../../../src/optimizers/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { updateGraph, updatesOf } from "../../helpers/optimizer-steps.js";

const { SGD, RMSprop, Adagrad, Adadelta, Adamax, Nadam, Lion } = gw.optimizers;

// Large gradients, then small ones, zeros, a change of sign and, last, a NaN; the learning rate
// changes as a schedule's would.
const STEPS = [[4, -2, 0], [0.5, 0.1, 0], [0, -0.1, 1], [-0.2, 0.05, 0], [0.1, 0, -3], [0.01, NaN, 0.01]].map((gradient, index) => ({
    "gradients": [gradient],
    "learningRate": [0.1, 0.1, 0.05, 0.05, 0.02, 0.02][index]
}));
const START = [0.5, -1, 2];

// Runs `rule(state, g, rate, t)` (for one value: it updates `state`, which holds `w` and the
// slots, and returns nothing; t counts the steps from 1) over STEPS from START, each value on its
// own, and gives after each step the weights and each slot: [step] -> { w, <slot>: values }.
function loop(slots, rule) {
    const states = START.map((w) => ({ w, ...slots }));
    return STEPS.map(({ "gradients": [gradient], learningRate }, index) => {
        states.forEach((state, position) => rule(state, gradient[position], learningRate, index + 1));
        return Object.fromEntries(Object.keys(states[0]).map((name) => [name, states.map((state) => state[name])]));
    });
}

// Checks an optimizer's weights and state after each step against the loop's, in float64 and
// float32: the slots are "optimizer/w/<slot>", and `shared` has the values of the optimizer's
// other variables after each step ({ "optimizer/step": [[1], [2], ...] }); there are no others.
async function agrees(optimizer, expected, shared = {}) {
    const nameOf = (name) => (name === "w" ? "w" : `optimizer/w/${name}`);
    for (const [dtype, tolerance] of [["float64", 1e-12], ["float32", 1e-6]]) {
        const after = await updatesOf(optimizer, [{ "name": "w", "shape": [3], dtype, "values": START }], STEPS);
        after.forEach((values, step) => {
            const names = Object.keys(expected[step]);
            assert.deepEqual([...values.keys()].sort(), [...names.map(nameOf), ...Object.keys(shared)].sort());
            for (const name of names) {
                assertClose(values.get(nameOf(name)), expected[step][name], tolerance);
            }
            for (const [name, steps] of Object.entries(shared)) {
                assertClose(values.get(name), steps[step], 1e-12);
            }
        });
    }
}

// The count of updates after each step, as "optimizer/step" holds it.
const COUNTS = STEPS.map((_, index) => [index + 1]);

test("SGD steps against the gradient, with Keras's momentum and Nesterov's", async () => {
    await agrees(new SGD(), loop({}, (state, g, rate) => {
        state.w -= rate * g;
    }));
    // Nesterov without momentum is plain SGD too, and keeps no velocity.
    await agrees(new SGD({ "nesterov": true }), loop({}, (state, g, rate) => {
        state.w -= rate * g;
    }));
    for (const nesterov of [false, true]) {
        await agrees(new SGD({ "momentum": 0.9, nesterov }), loop({ "m": 0 }, (state, g, rate) => {
            state.m = 0.9 * state.m - rate * g;
            state.w += nesterov ? 0.9 * state.m - rate * g : state.m;
        }));
    }
});

test("RMSprop divides by the root of the average square, or of the variance, with momentum or without", async () => {
    for (const centered of [false, true]) {
        for (const momentum of [0, 0.5]) {
            const slots = { "v": 0, ...(centered ? { "a": 0 } : {}), ...(momentum > 0 ? { "m": 0 } : {}) };
            await agrees(new RMSprop({ "rho": 0.8, momentum, centered }), loop(slots, (state, g, rate) => {
                state.v = 0.8 * state.v + 0.2 * g * g;
                let spread = state.v;
                if (centered) {
                    state.a = 0.8 * state.a + 0.2 * g;
                    spread = state.v - state.a * state.a;
                }
                const step = rate * g / Math.sqrt(spread + 1e-7);
                if (momentum > 0) {
                    state.m = momentum * state.m + step;
                    state.w -= state.m;
                } else {
                    state.w -= step;
                }
            }));
        }
    }
});

test("Adagrad divides by the root of all squared gradients so far, from initialAccumulatorValue", async () => {
    for (const start of [0.1, 0]) {
        await agrees(new Adagrad({ "initialAccumulatorValue": start, "epsilon": 1e-3 }), loop({ "a": start }, (state, g, rate) => {
            state.a += g * g;
            state.w -= rate * g / Math.sqrt(state.a + 1e-3);
        }));
    }
});

test("Adadelta scales each step by the ratio of the roots of the average squared change and gradient", async () => {
    await agrees(new Adadelta({ "rho": 0.8, "epsilon": 1e-2 }), loop({ "a": 0, "d": 0 }, (state, g, rate) => {
        state.a = 0.8 * state.a + (1 - 0.8) * g * g;
        const delta = -Math.sqrt(state.d + 1e-2) * g / Math.sqrt(state.a + 1e-2);
        state.d = 0.8 * state.d + (1 - 0.8) * delta * delta;
        state.w += rate * delta;
    }));
});

test("Adamax divides the corrected average gradient by the largest recent one", async () => {
    await agrees(new Adamax({ "beta1": 0.8, "beta2": 0.9, "epsilon": 1e-3 }), loop({ "m": 0, "u": 0 }, (state, g, rate, t) => {
        state.m = 0.8 * state.m + (1 - 0.8) * g;
        state.u = Math.max(0.9 * state.u, Math.abs(g));
        state.w -= rate / (1 - 0.8 ** t) * state.m / (state.u + 1e-3);
    }), { "optimizer/step": COUNTS });
});

test("Nadam steps with Nesterov's momentum, warming up as Keras's, from the product of the momenta so far", async () => {
    const momentumAt = (t) => 0.8 * (1 - 0.5 * 0.96 ** t);
    // The product of the momenta after each step: the optimizer keeps it in a float64 variable.
    const products = [1];
    STEPS.forEach((_, index) => products.push(products[index] * momentumAt(index + 1)));
    await agrees(new Nadam({ "beta1": 0.8, "beta2": 0.9, "epsilon": 1e-3 }), loop({ "m": 0, "v": 0 }, (state, g, rate, t) => {
        state.m = 0.8 * state.m + (1 - 0.8) * g;
        state.v = 0.9 * state.v + (1 - 0.9) * g * g;
        const [momentum, next, product] = [momentumAt(t), momentumAt(t + 1), products[t]];
        const estimate = state.m * (next / (1 - product * next)) + g * ((1 - momentum) / (1 - product));
        state.w -= estimate * rate / (Math.sqrt(state.v / (1 - 0.9 ** t)) + 1e-3);
    }), { "optimizer/step": COUNTS, "optimizer/momentumProduct": products.slice(1).map((product) => [product]) });
});

test("Lion steps by the learning rate in the sign of the momentum and gradient mixed, and averages them after", async () => {
    await agrees(new Lion({ "beta1": 0.8, "beta2": 0.9 }), loop({ "m": 0 }, (state, g, rate) => {
        const direction = Math.sign(0.8 * state.m + (1 - 0.8) * g);
        state.m = 0.9 * state.m + (1 - 0.9) * g;
        state.w -= rate * direction;
    }));
});

test("the optimizers keep their state in float32 at least, and check and save their options", () => {
    const optimizers = [
        new SGD({ "momentum": 0.5 }), new RMSprop({ "momentum": 0.5, "centered": true }), new Adagrad(), new Adadelta(), new Adamax(), new Nadam(), new Lion()
    ];
    for (const optimizer of optimizers) {
        for (const [dtype, state] of [["float16", "float32"], ["float64", "float64"]]) {
            const graph = updateGraph(optimizer, [{ "name": "w", "shape": [2], dtype }]);
            const slots = [...graph.variables.values()].filter((variable) => variable.name.startsWith("optimizer/w/"));
            assert.ok(slots.length > 0 && slots.every((variable) => variable.dtype === state), `${optimizer.constructor.typeName}, ${dtype}`);
        }
    }
    // Nadam's product of the momenta is one float64 value, whatever the variables' dtype.
    const product = updateGraph(new Nadam(), [{ "name": "w", "shape": [2], "dtype": "float16" }]).getVariable("optimizer/momentumProduct");
    assert.deepEqual([product.dtype, product.shape], ["float64", []]);

    const refused = (create, pattern) => assert.throws(create, (error) => error instanceof TypeError && pattern.test(error.message), String(pattern));
    refused(() => new SGD({ "momentum": 1.5 }), /"momentum" must be from 0 to 1/);
    refused(() => new SGD({ "nesterov": 1 }), /"nesterov" must be true or false/);
    refused(() => new RMSprop({ "rho": 1 }), /"rho" must be at least 0 and below 1/);
    refused(() => new RMSprop({ "epsilon": 0 }), /"epsilon" must be a positive number/);
    refused(() => new RMSprop({ "centered": "yes" }), /"centered" must be true or false/);
    refused(() => new Adagrad({ "initialAccumulatorValue": -0.1 }), /"initialAccumulatorValue" must be a non-negative number/);
    refused(() => new Adadelta({ "rho": 1 }), /"rho" must be at least 0 and below 1/);
    refused(() => new Adamax({ "beta2": -0.5 }), /"beta2" must be at least 0 and below 1/);
    refused(() => new Nadam({ "epsilon": -1 }), /"epsilon" must be a positive number/);
    refused(() => new Lion({ "beta1": 1.5 }), /"beta1" must be from 0 to 1/);
    refused(() => new Lion({ "epsilon": 1e-7 }), /gw\.optimizers\.Lion has no option "epsilon"/);
    refused(() => new SGD({ "lr": 0.1 }), /gw\.optimizers\.SGD has no option "lr"\. Its options: momentum, nesterov, dampening, learningRate, clipNorm, clipValue, weightDecay, excludeFromWeightDecay, accumulationSteps, ema, form, lossScale\./);

    // Keras's defaults: SGD's learning rate is 0.01, the others' 0.001.
    assert.deepEqual(optimizerSettings(new SGD()), { "type": "sgd", "learningRate": 0.01, "momentum": 0, "nesterov": false });
    assert.deepEqual(optimizerSettings(new RMSprop()), { "type": "rmsprop", "learningRate": 0.001, "rho": 0.9, "momentum": 0, "epsilon": 1e-7, "centered": false });
    assert.deepEqual(optimizerSettings(new Adagrad()), { "type": "adagrad", "learningRate": 0.001, "initialAccumulatorValue": 0.1, "epsilon": 1e-7 });
    assert.deepEqual(optimizerSettings(new Adadelta()), { "type": "adadelta", "learningRate": 0.001, "rho": 0.95, "epsilon": 1e-7 });
    assert.deepEqual(optimizerSettings(new Adamax()), { "type": "adamax", "learningRate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-7 });
    assert.deepEqual(optimizerSettings(new Nadam()), { "type": "nadam", "learningRate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-7 });
    assert.deepEqual(optimizerSettings(new Lion()), { "type": "lion", "learningRate": 0.001, "beta1": 0.9, "beta2": 0.99 });
    // Every option, through a file (JSON) and back.
    const schedule = new gw.optimizers.schedules.ExponentialDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "decayRate": 0.5 });
    for (const optimizer of [
        new SGD({ "learningRate": schedule, "momentum": 0.9, "nesterov": true, "weightDecay": 0.01, "clipValue": 1 }),
        new RMSprop({ "learningRate": 0.01, "rho": 0.95, "momentum": 0.1, "epsilon": 1e-6, "centered": true, "excludeFromWeightDecay": ["bias"], "weightDecay": 0.1 }),
        new Adagrad({ "learningRate": 0.5, "initialAccumulatorValue": 0, "epsilon": 1e-5, "clipNorm": 2 }),
        new Adadelta({ "learningRate": 1, "rho": 0.9, "epsilon": 1e-6 }),
        new Adamax({ "learningRate": 0.002, "beta1": 0.8, "beta2": 0.99, "epsilon": 1e-8, "weightDecay": 0.01 }),
        new Nadam({ "learningRate": schedule, "beta1": 0.95, "beta2": 0.98, "epsilon": 1e-6, "clipValue": 0.5 }),
        new Lion({ "learningRate": 1e-4, "beta1": 0.95, "beta2": 0.98, "weightDecay": 0.1, "excludeFromWeightDecay": ["bias"] })
    ]) {
        const settings = optimizerSettings(optimizer);
        const again = optimizerFromSettings(JSON.parse(JSON.stringify(settings)));
        assert.equal(again.constructor, optimizer.constructor);
        assert.deepEqual(optimizerSettings(again), settings);
    }
});
