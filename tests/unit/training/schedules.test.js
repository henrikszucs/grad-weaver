// The learning-rate schedules: each one's rates at chosen steps, worked out here from Keras's
// formulas, the options each checks, an optimizer that takes one, and their settings, which an
// optimizer's settings hold. Against Keras's own: tests/reference/keras-optimizers.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { optimizerFromSettings, optimizerSettings } from "../../../src/optimizers/index.js";
import { scheduleFromSettings, scheduleSettings } from "../../../src/optimizers/schedules/index.js";
import { assertClose } from "../../helpers/helpers.js";

const { schedules } = gw.optimizers;

// Checks a schedule's rates: step -> rate.
function rates(schedule, expected) {
    const steps = Object.keys(expected).map(Number);
    assertClose(steps.map((step) => schedule.rateAt(step)), steps.map((step) => expected[step]), 1e-15);
}

test("ExponentialDecay and InverseTimeDecay decay with the periods passed, or the whole ones", () => {
    const options = { "initialLearningRate": 0.1, "decaySteps": 10, "decayRate": 0.5 };
    rates(new schedules.ExponentialDecay(options), { "0": 0.1, "5": 0.1 * Math.SQRT1_2, "10": 0.05, "25": 0.1 * 0.5 ** 2.5 });
    rates(new schedules.ExponentialDecay({ ...options, "staircase": true }), { "0": 0.1, "9": 0.1, "10": 0.05, "25": 0.025 });
    rates(new schedules.InverseTimeDecay(options), { "0": 0.1, "5": 0.08, "20": 0.05, "25": 0.1 / 2.25 });
    rates(new schedules.InverseTimeDecay({ ...options, "staircase": true }), { "0": 0.1, "9": 0.1, "15": 0.1 / 1.5, "25": 0.05 });
});

test("PiecewiseConstantDecay gives each value up to and including its boundary", () => {
    rates(new schedules.PiecewiseConstantDecay({ "boundaries": [10, 20], "values": [1, 0.5, 0.1] }), { "0": 1, "10": 1, "11": 0.5, "20": 0.5, "21": 0.1, "1000": 0.1 });
    // Boundaries between steps, and none.
    rates(new schedules.PiecewiseConstantDecay({ "boundaries": [2.5], "values": [1, 0] }), { "2": 1, "3": 0 });
    rates(new schedules.PiecewiseConstantDecay({ "boundaries": [], "values": [0.3] }), { "0": 0.3, "99": 0.3 });
});

test("PolynomialDecay goes from the first rate to the last along a power, then stays, or starts again in longer periods", () => {
    const options = { "initialLearningRate": 0.1, "decaySteps": 10, "endLearningRate": 0.01, "power": 2 };
    rates(new schedules.PolynomialDecay(options), { "0": 0.1, "5": 0.09 * 0.25 + 0.01, "10": 0.01, "15": 0.01 });
    // With cycle, the period is the first multiple of decaySteps that the step does not pass.
    rates(new schedules.PolynomialDecay({ ...options, "cycle": true }), { "0": 0.1, "10": 0.01, "11": 0.09 * 0.45 ** 2 + 0.01, "15": 0.09 * 0.25 ** 2 + 0.01, "30": 0.01 });
    // Keras's defaults: a line to 0.0001.
    rates(new schedules.PolynomialDecay({ "initialLearningRate": 1, "decaySteps": 4 }), { "1": 0.9999 * 0.75 + 0.0001, "4": 0.0001 });
});

test("CosineDecay follows half a cosine down to alpha of the rate, after a linear warmup if asked", () => {
    rates(new schedules.CosineDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "alpha": 0.1 }), { "0": 0.1, "5": 0.1 * (0.9 * 0.5 + 0.1), "10": 0.01, "20": 0.01 });
    // From 0 up to 0.2 in 5 steps, then down from there.
    const warm = new schedules.CosineDecay({ "initialLearningRate": 0, "decaySteps": 10, "alpha": 0.1, "warmupTarget": 0.2, "warmupSteps": 5 });
    rates(warm, { "0": 0, "2": 0.08, "5": 0.2, "10": 0.2 * (0.9 * 0.5 + 0.1), "15": 0.02, "100": 0.02 });
});

test("CosineDecayRestarts starts the cosine again, in periods tMul times longer, mMul times as high as the one before", () => {
    const options = { "initialLearningRate": 1, "firstDecaySteps": 10, "mMul": 0.5 };
    // Periods of 10, 20, 40 steps: restarts at steps 10, 30 and 70.
    rates(new schedules.CosineDecayRestarts(options), { "0": 1, "5": 0.5, "10": 0.5, "20": 0.25, "30": 0.25, "60": 0.25 * 0.5 * (1 + Math.cos(0.75 * Math.PI)), "70": 0.125 });
    // mMul lowers the cosine, not the floor of alpha, which stays alpha · initialLearningRate.
    rates(new schedules.CosineDecayRestarts({ ...options, "tMul": 1, "alpha": 0.2 }), { "10": 0.8 * 0.5 + 0.2, "15": 0.8 * 0.5 * 0.5 + 0.2, "25": 0.8 * 0.25 * 0.5 + 0.2 });
    // A restart on its step, where the logarithm that counts them rounds to the period before:
    // 211 is 13.1875 periods of 16 with a tMul of 1.5, the start of the sixth; 331 is 3.31
    // periods of 100 with a tMul of 1.1 (whose powers binary does not hold), the start of the
    // fourth. Keras's formula gives the end of the period before, 0.
    rates(new schedules.CosineDecayRestarts({ ...options, "firstDecaySteps": 16, "tMul": 1.5 }), { "211": 0.5 ** 5 });
    rates(new schedules.CosineDecayRestarts({ ...options, "firstDecaySteps": 100, "tMul": 1.1 }), { "331": 0.125 });
});

test("a schedule's options are checked, and an optimizer takes a schedule as its learning rate", () => {
    const refused = (create, pattern) => assert.throws(create, (error) => error instanceof TypeError && pattern.test(error.message), String(pattern));
    refused(() => new schedules.ExponentialDecay({ "initialLearningRate": 0.1, "decayRate": 0.5 }), /"decaySteps" must be a positive number/);
    refused(() => new schedules.InverseTimeDecay({ "initialLearningRate": -1, "decaySteps": 1, "decayRate": 1 }), /"initialLearningRate" must be a non-negative number/);
    refused(() => new schedules.ExponentialDecay({ "initialLearningRate": 0.1, "decaySteps": 1, "decayRate": 0.5, "staircase": 1 }), /"staircase" must be true or false/);
    refused(() => new schedules.PiecewiseConstantDecay({ "boundaries": [2, 1], "values": [1, 1, 1] }), /"boundaries" must be an array of finite numbers in increasing order/);
    refused(() => new schedules.PiecewiseConstantDecay({ "boundaries": [1], "values": [1] }), /"values" must be an array of one more rate than there are boundaries/);
    refused(() => new schedules.PiecewiseConstantDecay({ "boundaries": [1], "values": [1, NaN] }), /"values\[1\]" must be a non-negative number/);
    refused(() => new schedules.PolynomialDecay({ "initialLearningRate": 0.1, "decaySteps": 0 }), /"decaySteps" must be a positive number/);
    refused(() => new schedules.CosineDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "warmupTarget": "1" }), /"warmupTarget" must be a non-negative number/);
    refused(() => new schedules.CosineDecayRestarts({ "initialLearningRate": 0.1, "firstDecaySteps": 10, "tMul": 0.5 }), /"tMul" must be a number of at least 1/);
    refused(() => new schedules.CosineDecayRestarts({ "initialLearningRate": 0.1, "firstDecaySteps": 10, "t_mul": 2 }), /gw\.optimizers\.schedules\.CosineDecayRestarts has no option "t_mul"/);

    const schedule = new schedules.CosineDecay({ "initialLearningRate": 0.1, "decaySteps": 10 });
    const adam = new gw.optimizers.Adam({ "learningRate": schedule });
    assert.equal(adam.learningRate, schedule);
    assert.deepEqual([0, 5, 10].map((step) => adam.learningRateAt(step)), [0, 5, 10].map((step) => schedule.rateAt(step)));
    // A schedule of one's own: its rates are checked as a function's are.
    class Broken extends schedules.LearningRateSchedule {
        rateAt(step) {
            return step < 2 ? 0.1 : -1;
        }
    }
    const broken = new gw.optimizers.Adam({ "learningRate": new Broken() });
    assert.equal(broken.learningRateAt(1), 0.1);
    assert.throws(() => broken.learningRateAt(2), /The learning rate for step 2 is -1/);
    assert.throws(() => new schedules.LearningRateSchedule().rateAt(0), /must implement rateAt/);
});

test("a built-in schedule is saved in its optimizer's settings and created again; one of one's own is not saved", () => {
    const made = [
        new schedules.ExponentialDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "decayRate": 0.5, "staircase": true }),
        new schedules.InverseTimeDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "decayRate": 0.5 }),
        new schedules.PiecewiseConstantDecay({ "boundaries": [10, 20], "values": [1, 0.5, 0.1] }),
        new schedules.PolynomialDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "cycle": true }),
        new schedules.CosineDecay({ "initialLearningRate": 0, "decaySteps": 10, "warmupTarget": 0.2, "warmupSteps": 5 }),
        new schedules.CosineDecay({ "initialLearningRate": 0.1, "decaySteps": 10 }),
        new schedules.CosineDecayRestarts({ "initialLearningRate": 0.1, "firstDecaySteps": 10, "tMul": 1.5 })
    ];
    for (const schedule of made) {
        const settings = scheduleSettings(schedule);
        // As a file holds them: JSON.
        const again = scheduleFromSettings(JSON.parse(JSON.stringify(settings)));
        assert.equal(again.constructor, schedule.constructor);
        assert.deepEqual(scheduleSettings(again), settings);
        assert.deepEqual([0, 3, 7, 12, 40].map((step) => again.rateAt(step)), [0, 3, 7, 12, 40].map((step) => schedule.rateAt(step)), settings.type);
    }
    assert.deepEqual(scheduleSettings(made[4]), { "type": "cosineDecay", "initialLearningRate": 0, "decaySteps": 10, "alpha": 0, "warmupTarget": 0.2, "warmupSteps": 5 });
    assert.equal("warmupTarget" in scheduleSettings(made[5]), false);

    // Inside an optimizer's settings.
    const settings = optimizerSettings(new gw.optimizers.AdamW({ "learningRate": made[2] }));
    assert.deepEqual(settings.learningRate, { "type": "piecewiseConstantDecay", "boundaries": [10, 20], "values": [1, 0.5, 0.1] });
    const optimizer = optimizerFromSettings(JSON.parse(JSON.stringify(settings)));
    assert.ok(optimizer.learningRate instanceof schedules.PiecewiseConstantDecay);
    assert.equal(optimizer.learningRateAt(15), 0.5);
    assert.throws(() => optimizerFromSettings({ ...settings, "learningRate": { "type": "cyclic" } }), /unknown type "cyclic"/);
    assert.throws(() => optimizerFromSettings({ ...settings, "learningRate": { ...settings.learningRate, "values": [1] } }), /"values" must be an array/);

    // A schedule of one's own, even a subclass of a built-in one, makes the settings null, as
    // a function does.
    class Mine extends schedules.CosineDecay {}
    assert.equal(scheduleSettings(new Mine({ "initialLearningRate": 0.1, "decaySteps": 10 })), null);
    assert.equal(optimizerSettings(new gw.optimizers.Adam({ "learningRate": new Mine({ "initialLearningRate": 0.1, "decaySteps": 10 }) })), null);
    assert.equal(optimizerSettings(new gw.optimizers.Adam({ "learningRate": () => 0.1 })), null);
});
