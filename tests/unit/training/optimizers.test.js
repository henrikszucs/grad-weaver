// The optimizers' arithmetic in models: Adam as published, AdamW's weight decay (also of the
// float32 master of a float16 weight), AdamW without decay as Adam, and an optimizer of one's own
// that writes only its rule, checked against updates by hand. Outside a model:
// optimizer-rules.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { arrayDataset } from "../../helpers/models.js";

const { Tensor, Dataset } = gw.data;
const { Input, Dense, Layer } = gw.layers;

// A layer with one weight of any dtype: output = x * weight.
class Scale extends Layer {
    static typeName = "scale";

    constructor(options) {
        super(options);
        this.weightDType = options.weightDType;
        this.start = options.start;
    }

    build() {
        const start = this.start;
        class Start extends gw.initializers.Initializer {
            initialize() {
                return [start];
            }
        }
        this.weight = this.addVariable("weight", [1, 1], { "dtype": this.weightDType, "initializer": new Start() });
        this.steps = this.addVariable("steps", [], { "dtype": "int32" });
    }

    call([x], ops) {
        return ops.matmul(x, ops.read(this.weight));
    }
}

// Trains y = 0 on x = 1 for some steps and returns the weight after each.
async function weightsAfter(steps, dtype, start, optimizer) {
    const input = new Input({ "shape": [1], dtype });
    const scale = new Scale({ "weightDType": dtype, start }).connect(input);
    assert.equal(scale.steps === undefined, true);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scale],
        "losses": [new gw.losses.MeanSquaredError()],
        optimizer
    });
    // Only float variables are trained.
    assert.equal(scale.weight.trainable, true);
    assert.equal(scale.steps.trainable, false);
    const dataset = new Dataset(async () => ({ "x": new Tensor([1], [1], { dtype }), "y": new Tensor([0], [1], { dtype }) }));
    dataset.add(0);
    const weights = [];
    for (let step = 0; step < steps; step++) {
        await model.fit(dataset, { "epochs": 1 });
        using probe = new Tensor([1], [1, 1], { dtype });
        const result = await model.predict(probe);
        weights.push((await result.data())[0]);
        result.dispose();
    }
    await model.dispose();
    return weights;
}

// Adam as published (Kingma & Ba 2015), for the loss (weight * 1 - 0)^2. With a weight decay
// it is AdamW (Loshchilov & Hutter 2019): the weight first loses learningRate * weightDecay of
// itself, then gets Adam's update. The learning rate may be a function of the step (from 0).
function adamByHand(steps, start, learningRate, { beta1 = 0.9, beta2 = 0.999, epsilon = 1e-7, weightDecay = 0 } = {}) {
    let weight = start;
    let m = 0;
    let v = 0;
    const weights = [];
    for (let t = 1; t <= steps; t++) {
        const rate = typeof learningRate === "function" ? learningRate(t - 1) : learningRate;
        const gradient = 2 * weight;
        m = beta1 * m + (1 - beta1) * gradient;
        v = beta2 * v + (1 - beta2) * gradient * gradient;
        weight -= rate * weightDecay * weight;
        weight -= rate * (m / (1 - beta1 ** t)) / (Math.sqrt(v / (1 - beta2 ** t)) + epsilon);
        weights.push(weight);
    }
    return weights;
}

test("Adam follows the published algorithm, at the precision of the variable", async () => {
    const expected = adamByHand(5, 0.5, 0.1);
    assertClose(await weightsAfter(5, "float64", 0.5, new gw.optimizers.Adam({ "learningRate": 0.1 })), expected, 1e-12);
    assertClose(await weightsAfter(5, "float32", 0.5, new gw.optimizers.Adam({ "learningRate": 0.1 })), expected, 1e-6);
});

test("Adam trains a float16 variable with small gradients", async () => {
    // The squared gradient (4e-6) is below what float16 can hold next to 1; the averages are
    // kept in float32, so every step still moves the weight by about the learning rate.
    const weights = await weightsAfter(3, "float16", 0.001, new gw.optimizers.Adam({ "learningRate": 0.0001 }));
    assertClose(weights, adamByHand(3, 0.001, 0.0001), 0.02);
    assert.ok(weights[2] < weights[1] && weights[1] < weights[0] && weights[2] > 0, weights.join(", "));
});

test("AdamW decays each weight by learningRate * weightDecay of itself, then gives it Adam's update", async () => {
    // The learning rate changes from step to step, and the decay follows it.
    const learningRate = (step) => 0.1 / (1 + step);
    const expected = adamByHand(2, 0.5, learningRate, { "weightDecay": 0.5 });
    const adamW = () => new gw.optimizers.AdamW({ learningRate, "weightDecay": 0.5 });
    assertClose(await weightsAfter(2, "float64", 0.5, adamW()), expected, 1e-12);
    assertClose(await weightsAfter(2, "float32", 0.5, adamW()), expected, 1e-6);
    // Without the decay, Adam ends far from there.
    const adam = adamByHand(2, 0.5, learningRate);
    assert.ok(Math.abs(adam[1] - expected[1]) > 0.01, `${adam[1]} ${expected[1]}`);
});

test("AdamW decays the float32 master of a float16 variable", async () => {
    // x = 0 gives the weight a gradient of 0, so that only the decay moves it. Each step takes
    // 1e-4 of the weight, less than half the gap between 1 and the float16 value below it:
    // decaying the float16 value itself would leave it at 1 for ever. Without loss scaling, which
    // would skip the first step: the gradient of a float16 loss starts as the scale, 65,536, which
    // float16 cannot hold (tests/unit/training/loss-scale.test.js).
    const input = new Input({ "shape": [1], "dtype": "float16" });
    const scale = new Scale({ "weightDType": "float16", "start": 1 }).connect(input);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scale],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.1, "weightDecay": 0.001, "lossScale": false })
    });
    assert.equal(scale.weight.masterDType, "float32");
    const dataset = new Dataset(async () => ({ "x": new Tensor([0], [1], { "dtype": "float16" }), "y": new Tensor([0], [1], { "dtype": "float16" }) }));
    dataset.add(0);
    await model.fit(dataset, { "epochs": 4 });

    using probe = new Tensor([1], [1, 1], { "dtype": "float16" });
    const weightOf = async (options) => {
        const result = await model.predict(probe, options);
        const [value] = await result.data();
        result.dispose();
        return value;
    };
    assertClose([await weightOf({ "weights": "master" })], [(1 - 0.1 * 0.001) ** 4], 1e-6);
    // The float16 weight is the master rounded, one float16 step below 1.
    assert.equal(await weightOf(), 1 - 2 ** -11);
    await model.dispose();
});

test("AdamW without weight decay trains exactly as Adam", async () => {
    const samples = Array.from({ "length": 8 }, (_, index) => ({ "x": [index / 8, Math.sin(index), 1 - index / 8], "y": [index / 4 - 1] }));
    const train = async (optimizer) => {
        const input = new Input({ "shape": [3] });
        const hidden = new Dense({ "units": 5, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const single = new Dense({ "units": 1, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
        // A float16 weight, which is trained in a float32 master.
        const output = new Scale({ "weightDType": "float16", "start": 0.75 }).connect(single);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], optimizer });
        const history = await model.fit(arrayDataset(samples, { "batch": 4 }), { "epochs": 3 });
        using probe = new Tensor([0.3, -0.2, 0.9], [1, 3]);
        const result = await model.predict(probe, { "weights": "master" });
        const prediction = Array.from(await result.data());
        result.dispose();
        await model.dispose();
        return { history, prediction };
    };
    const adam = await train(new gw.optimizers.Adam({ "learningRate": 0.05 }));
    assert.deepEqual(await train(new gw.optimizers.AdamW({ "learningRate": 0.05, "weightDecay": 0 })), adam);
    // The default decay changes the result.
    assert.notDeepEqual((await train(new gw.optimizers.AdamW({ "learningRate": 0.05 }))).prediction, adam.prediction);
});

test("an optimizer of one's own writes only its rule with updateEach(), and gets weight decay and schedules", async () => {
    // Plain gradient descent: w <- w - learningRate * g.
    class Descent extends gw.optimizers.Optimizer {
        apply(graph, ops, updates, learningRate) {
            this.updateEach(graph, ops, updates, learningRate, ({ gradient, scalar }) => {
                const change = ops.mul(gradient, scalar(learningRate));
                return (weight) => ops.sub(weight, change);
            });
        }
    }
    // The loss (w * 1 - 0)^2 has the gradient 2w: each step takes w <- w - rate * decay * w - rate * 2w.
    const byHand = (steps, start, rateAt, decay) => {
        let weight = start;
        return Array.from({ "length": steps }, (_, step) => {
            const rate = rateAt(step);
            const gradient = 2 * weight;
            weight = weight - rate * decay * weight - rate * gradient;
            return weight;
        });
    };
    const schedule = new gw.optimizers.schedules.ExponentialDecay({ "initialLearningRate": 0.1, "decaySteps": 1, "decayRate": 0.5 });
    const expected = byHand(3, 0.5, (step) => 0.1 * 0.5 ** step, 0.2);
    assertClose(await weightsAfter(3, "float64", 0.5, new Descent({ "learningRate": schedule, "weightDecay": 0.2 })), expected, 1e-12);
    assertClose(await weightsAfter(3, "float32", 0.5, new Descent({ "learningRate": schedule, "weightDecay": 0.2 })), expected, 1e-6);
    // A float16 weight is updated in its float32 master (without loss scaling, as above).
    assertClose(await weightsAfter(3, "float16", 0.5, new Descent({ "learningRate": schedule, "weightDecay": 0.2, "lossScale": false })), expected, 1e-3);
});
