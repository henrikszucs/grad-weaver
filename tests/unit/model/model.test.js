// Models end to end: the README example, custom parts, and the errors a user can run into.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import cuda from "../../../src/backend/cuda/index.js";
import vulkan from "../../../src/backend/vulkan/index.js";
import webgpu from "../../../src/backend/webgpu/index.js";
import { Random } from "../../../src/core/random.js";
import { assertClose } from "../../helpers/helpers.js";
import { arrayDataset } from "../../helpers/models.js";

const { Tensor, Dataset } = gw.data;
const { Input, Dense, Flatten, Layer } = gw.layers;

// A dataset over definitions that already hold their values: { x: number[], y: number[] }.
async function valuesOf(tensor) {
    const values = Array.from(await tensor.data());
    tensor.dispose();
    return values;
}

test("the README example trains, evaluates and predicts on the \"js\" backend", async () => {
    const before = gw.memory();

    // Add backend
    await gw.backend.addResource({ "id": "cpu", "backend": "js" });

    // Create layers
    const input = new Flatten({ "shape": [128] });
    const dense = new Dense({
        "units": 128,
        "activation": "relu",
        "kernelInitializer": new gw.initializers.HeNormal()
    });
    const output = new Dense({ "units": 10 });

    // Connect layers
    dense.connect(input);
    output.connect(dense);

    // Create model
    const myModel = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "metrics": [new gw.metrics.PSNR()],
        "lossWeights": [1.0],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
        "resources": ["cpu"]
    });

    // Create datasets. The README fetches files; here the data is made up: the ten targets
    // are fixed sums of the inputs, which a network can learn.
    const random = new Random(1, "data");
    const trainDataset = new Dataset(async (data) => ({
        "x": new Tensor(new Float32Array(data.lr), [128]),
        "y": new Tensor(new Float32Array(data.hr), [10])
    }), {
        "seed": 42,
        "cacheMemory": 1024 * 1024,
        "batch": 32,
        "shuffle": true
    });
    for (let i = 0; i < 160; i++) {
        const lr = Array.from({ "length": 128 }, () => random.uniform());
        const hr = Array.from({ "length": 10 }, (_, k) => (lr[k] + lr[k + 10] + lr[k + 20]) / 3);
        trainDataset.add({ lr, hr });
    }
    const valDataset = trainDataset.split(0.2);
    assert.equal(trainDataset.size, 128);
    assert.equal(valDataset.size, 32);

    // Training loop with callbacks
    const seen = [];
    const history = await myModel.fit(trainDataset, {
        "epochs": 10,
        "validationData": valDataset,
        "callbacks": {
            "onEpochEnd": (epoch, logs) => {
                seen.push([epoch, logs.losses.train[0], logs.losses.val[0], logs.metrics.train[0], logs.metrics.val[0]]);
            }
        }
    });
    assert.equal(history.length, 10);
    assert.deepEqual(seen.map(([epoch]) => epoch), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert.ok(seen.every((entry) => entry.every(Number.isFinite)), "every logged number is finite");

    // The loss goes down, on the training and on the validation data, and PSNR goes up.
    const first = history[0];
    const last = history[9];
    // (Forty steps at the README's learning rate of 0.001: a clear drop, not convergence.)
    console.log(`README example: loss ${first.losses.train[0].toFixed(4)} -> ${last.losses.train[0].toFixed(4)}, validation loss ${first.losses.val[0].toFixed(4)} -> ${last.losses.val[0].toFixed(4)}, PSNR ${first.metrics.train[0].toFixed(2)} -> ${last.metrics.train[0].toFixed(2)} dB`);
    assert.ok(last.losses.train[0] < first.losses.train[0] * 0.5, `training loss ${first.losses.train[0]} -> ${last.losses.train[0]}`);
    assert.ok(last.losses.val[0] < first.losses.val[0] * 0.7, `validation loss ${first.losses.val[0]} -> ${last.losses.val[0]}`);
    assert.ok(last.metrics.train[0] > first.metrics.train[0] + 3, `training PSNR ${first.metrics.train[0]} -> ${last.metrics.train[0]}`);

    // Evaluation: the same numbers as the last validation pass.
    const logs = await myModel.evaluate(valDataset);
    assertClose(logs.losses, last.losses.val);
    assertClose(logs.metrics, last.metrics.val);
    // PSNR is 10 * log10(1 / mean squared error), and the loss is that error.
    assertClose(logs.metrics, [10 * Math.log10(1 / logs.losses[0])], 1e-4);

    // Inference (inputs include the batch dimension)
    const prediction = await myModel.predict(new Tensor(new Float32Array(128).fill(0.5), [1, 128]));
    assert.deepEqual(prediction.shape, [1, 10]);
    assert.equal(prediction.dtype, "float32");
    // Every target is a mean of inputs, so all-0.5 inputs should give roughly 0.5.
    for (const value of await prediction.data()) {
        assert.ok(Math.abs(value - 0.5) < 0.4, `prediction ${value} is near 0.5`);
    }
    prediction.dispose();

    // Free everything; only the tensor passed to predict() above is still alive.
    await myModel.dispose();
    trainDataset.dispose();
    valDataset.dispose();
    assert.equal(gw.memory().tensors, before.tensors + 1);
    await gw.backend.removeResource("cpu");
});

test("a single dense layer learns a line", async () => {
    // y = 2x + 1
    const samples = Array.from({ "length": 32 }, (_, index) => ({ "x": [index / 16 - 1], "y": [2 * (index / 16 - 1) + 1] }));
    const dataset = arrayDataset(samples, { "batch": 8, "shuffle": true });

    const input = new Input({ "shape": [1] });
    const line = new Dense({ "units": 1 }).connect(input);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [line],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 })
    });

    const history = await model.fit(dataset, { "epochs": 60 });
    assert.ok(history.at(-1).losses.train[0] < 1e-4, `loss ${history.at(-1).losses.train[0]}`);
    assert.deepEqual(history[0].losses.val, []);
    assert.deepEqual(history[0].metrics, { "train": [], "val": [] });

    using points = new Tensor([0, 1, -3], [3, 1]);
    assertClose(await valuesOf(await model.predict(points)), [1, 3, -5], 0.02);
    await model.dispose();
});

test("training is repeatable: the same names and seeds give the same result", async () => {
    const train = async () => {
        const input = new Input({ "shape": [3], "name": "repeat_input" });
        const hidden = new Dense({ "units": 4, "activation": "relu", "name": "repeat_hidden" }).connect(input);
        const output = new Dense({ "units": 2, "name": "repeat_output" }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [output],
            "losses": [new gw.losses.MeanSquaredError()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
        });
        const dataset = arrayDataset([
            { "x": [1, 2, 3], "y": [1, 0] },
            { "x": [3, 2, 1], "y": [0, 1] },
            { "x": [0, 1, 0], "y": [1, 1] }
        ], { "batch": 2, "shuffle": true, "seed": 9 });
        const history = await model.fit(dataset, { "epochs": 5 });
        using probe = new Tensor([1, 1, 1], [1, 3]);
        const prediction = await valuesOf(await model.predict(probe));
        await model.dispose();
        return { "losses": history.map((logs) => logs.losses.train[0]), prediction };
    };
    const first = await train();
    const second = await train();
    assert.deepEqual(second, first);
});

test("custom layers, a custom activation, a custom loss, a skip connection and two outputs", async () => {
    gw.activations.define("testLeakyRelu", (x, ops) => ops.select(ops.greater(x, 0), x, ops.mul(x, 0.01)));

    class Add extends Layer {
        call([a, b], ops) {
            return ops.add(a, b);
        }
    }

    class Scale extends Layer {
        constructor(options = {}) {
            super(options);
            this.decay = options.decay ?? 0;
        }

        build([inputShape]) {
            this.factor = this.addVariable("factor", [inputShape.at(-1)], { "initializer": new gw.initializers.HeNormal() });
        }

        call([x], ops, context) {
            const factor = ops.read(this.factor);
            if (context.training && this.decay > 0) {
                context.addLoss(ops.mul(this.decay, ops.reduceSum(ops.mul(factor, factor))));
            }
            return ops.mul(x, factor);
        }
    }

    class MeanAbsoluteError extends gw.losses.Loss {
        call(yTrue, yPred, ops) {
            return ops.reduceMean(ops.abs(ops.sub(yTrue, yPred)), [1]);
        }
    }

    const input = new Input({ "shape": [4] });
    const first = new Dense({ "units": 4, "activation": "testLeakyRelu" }).connect(input);
    const second = new Dense({ "units": 4, "activation": (x, ops) => ops.relu(x) }).connect(first);
    const scaled = new Scale({ "decay": 0.001 }).connect(second);
    const sum = new Add().connect(first, scaled);
    const classes = new Dense({ "units": 2, "name": "classes" }).connect(sum);
    const quality = new Dense({ "units": 1, "name": "quality" }).connect(sum);
    assert.match(sum.name, /^add_\d+$/);
    assert.match(scaled.name, /^scale_\d+$/);

    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [classes, quality],
        "losses": [new gw.losses.MeanSquaredError(), new MeanAbsoluteError()],
        "lossWeights": [1.0, 0.5],
        "metrics": [new gw.metrics.PSNR({ "output": 0 }), new gw.metrics.PSNR({ "output": 1, "maxValue": 2 })],
        "optimizer": new gw.optimizers.Adam({ "learningRate": (step) => 0.02 * Math.min(1, (step + 1) / 5), "clipNorm": 1.0 })
    });

    const random = new Random(5, "two-outputs");
    const dataset = new Dataset(async (item) => ({
        "x": new Tensor(item.features, [4]),
        "y": [new Tensor(item.classes, [2]), new Tensor([item.quality], [1])]
    }), { "batch": 8 });
    for (let i = 0; i < 40; i++) {
        const features = Array.from({ "length": 4 }, () => random.uniform());
        dataset.add({ features, "classes": [features[0], features[1]], "quality": features[2] + features[3] });
    }

    const history = await model.fit(dataset, { "epochs": 40 });
    const [start, end] = [history[0], history.at(-1)];
    assert.equal(start.losses.train.length, 2);
    assert.equal(start.metrics.train.length, 2);
    assert.ok(end.losses.train[0] < start.losses.train[0] * 0.5, `first loss ${start.losses.train[0]} -> ${end.losses.train[0]}`);
    assert.ok(end.losses.train[1] < start.losses.train[1] * 0.5, `second loss ${start.losses.train[1]} -> ${end.losses.train[1]}`);

    // predict() returns an array when it is given an array.
    using features = new Tensor([0.5, 0.5, 0.5, 0.5], [1, 4]);
    const [classScores, qualityScore] = await model.predict([features]);
    assert.deepEqual(classScores.shape, [1, 2]);
    assert.deepEqual(qualityScore.shape, [1, 1]);
    classScores.dispose();
    qualityScore.dispose();
    await model.dispose();
});

test("a shared layer uses one set of weights in two places", async () => {
    // Two inputs go through the same dense layer; the outputs are added.
    const left = new Input({ "shape": [2] });
    const right = new Input({ "shape": [2] });
    const encoder = new Dense({ "units": 1, "useBias": false }).connect(left);
    const twin = encoder.share().connect(right);
    assert.notEqual(twin.name, encoder.name);
    assert.ok(twin instanceof Dense);

    class Add extends Layer {
        static typeName = "sharedAdd";

        call([a, b], ops) {
            return ops.add(a, b);
        }
    }
    const sum = new Add().connect(encoder, twin);
    assert.match(sum.name, /^sharedAdd_\d+$/);

    const model = await gw.model.create({
        "inputs": [left, right],
        "outputs": [sum],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 })
    });

    // Because the weights are shared, swapping the inputs cannot change the result.
    using a = new Tensor([1, 2], [1, 2]);
    using b = new Tensor([-3, 0.5], [1, 2]);
    const [forward] = await model.predict([a, b]);
    const [swapped] = await model.predict([b, a]);
    assertClose(await valuesOf(forward), await valuesOf(swapped));

    // Target: the sum of all four numbers, which needs both weights to become 1.
    const random = new Random(2, "shared");
    const dataset = new Dataset(async (item) => ({
        "x": [new Tensor(item.a, [2]), new Tensor(item.b, [2])],
        "y": new Tensor([item.a[0] + item.a[1] + item.b[0] + item.b[1]], [1])
    }), { "batch": 8 });
    for (let i = 0; i < 32; i++) {
        dataset.add({ "a": [random.normal(), random.normal()], "b": [random.normal(), random.normal()] });
    }
    await model.fit(dataset, { "epochs": 80 });
    using ones = new Tensor([1, 0], [1, 2]);
    using zeros = new Tensor([0, 1], [1, 2]);
    const [total] = await model.predict([ones, zeros]);
    assertClose(await valuesOf(total), [2], 0.05);
    await model.dispose();
});

test("a frozen layer does not change", async () => {
    const input = new Input({ "shape": [2] });
    const frozen = new Dense({ "units": 2, "trainable": false }).connect(input);
    assert.equal(frozen.trainable, false);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [frozen],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.1 })
    });
    using probe = new Tensor([1, -1], [1, 2]);
    const before = await valuesOf(await model.predict(probe));
    await model.fit(arrayDataset([{ "x": [1, 2], "y": [5, 5] }]), { "epochs": 5 });
    assert.deepEqual(await valuesOf(await model.predict(probe)), before);
    await model.dispose();
});

test("callbacks, the learning-rate schedule and stopping early", async () => {
    const steps = [];
    const input = new Input({ "shape": [1] });
    const output = new Dense({ "units": 1 }).connect(input);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "metrics": [new gw.metrics.PSNR()],
        "optimizer": new gw.optimizers.Adam({
            "learningRate": (step) => {
                steps.push(step);
                return 0.01;
            }
        })
    });
    const dataset = arrayDataset([{ "x": [1], "y": [1] }, { "x": [2], "y": [2] }, { "x": [3], "y": [3] }], { "batch": 2 });

    const batches = [];
    let predictionsInCallback = 0;
    const history = await model.fit(dataset, {
        "epochs": 2,
        "callbacks": {
            "onBatchEnd": (batch, logs) => {
                batches.push(batch);
                assert.equal(logs.losses.length, 1);
                assert.equal(logs.metrics.length, 1);
                assert.ok(Number.isFinite(logs.losses[0]));
            },
            // fit() waits for an async callback, and the model can be used inside it.
            "onEpochEnd": async () => {
                await new Promise((resolve) => setTimeout(resolve, 5));
                using probe = new Tensor([1], [1, 1]);
                (await model.predict(probe)).dispose();
                predictionsInCallback++;
            }
        }
    });
    assert.equal(history.length, 2);
    assert.deepEqual(batches, [0, 1, 0, 1]);
    assert.equal(predictionsInCallback, 2);
    // The schedule is asked once per step, counting from 0 across epochs and fit() calls.
    assert.deepEqual(steps, [0, 1, 2, 3]);

    // Stopping: after the third step, in the second epoch. Only the finished epoch is returned.
    const stop = new AbortController();
    let count = 0;
    const stopped = await model.fit(dataset, {
        "epochs": 50,
        "signal": stop.signal,
        "callbacks": {
            "onBatchEnd": () => {
                count++;
                if (count === 3) {
                    stop.abort();
                }
            }
        }
    });
    assert.equal(stopped.length, 1);
    assert.equal(count, 3);
    assert.deepEqual(steps, [0, 1, 2, 3, 4, 5, 6]);
    await model.dispose();
});

test("calls on one model run in the order they were made", async () => {
    const input = new Input({ "shape": [1] });
    const output = new Dense({ "units": 1 }).connect(input);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.1 })
    });
    const dataset = arrayDataset([{ "x": [1], "y": [3] }]);
    using probe = new Tensor([1], [1, 1]);

    // Not awaited one by one: the second prediction must see the trained weights.
    const before = model.predict(probe);
    const training = model.fit(dataset, { "epochs": 30 });
    const after = model.predict(probe);
    const [first, , second] = await Promise.all([before, training, after]);
    const [start] = await valuesOf(first);
    const [end] = await valuesOf(second);
    assert.ok(Math.abs(end - 3) < Math.abs(start - 3), `${start} -> ${end}`);

    // A failed call does not block the ones after it.
    await assert.rejects(model.fit(dataset, { "epochs": 0 }), /"epochs"/);
    (await model.predict(probe)).dispose();
    await model.dispose();
});

test("model.create() explains what is wrong with the layers", async () => {
    const options = (overrides) => ({
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam(),
        ...overrides
    });
    const input = () => new Input({ "shape": [2] });

    const loose = new Dense({ "units": 1, "name": "loose" });
    await assert.rejects(gw.model.create(options({ "inputs": [input()], "outputs": [loose] })), /Layer "loose" is not connected to anything/);

    const a = new Dense({ "units": 2, "name": "cycle_a" });
    const b = new Dense({ "units": 2, "name": "cycle_b" }).connect(a);
    a.connect(b);
    await assert.rejects(gw.model.create(options({ "inputs": [input()], "outputs": [b] })), /form a cycle/);

    const listed = input();
    const hidden = input();
    class Add extends Layer {
        call([x, y], ops) {
            return ops.add(x, y);
        }
    }
    const both = new Add().connect(listed, hidden);
    await assert.rejects(gw.model.create(options({ "inputs": [listed], "outputs": [both] })), /is a model input, but it is not listed in "inputs"/);

    const unused = input();
    const used = input();
    await assert.rejects(gw.model.create(options({ "inputs": [used, unused], "outputs": [new Dense({ "units": 1 }).connect(used)] })), /is not used by any output/);

    await assert.rejects(gw.model.create(options({ "inputs": [new Dense({ "units": 1 })], "outputs": [new Dense({ "units": 1 })] })), /is listed in "inputs" but has no "shape"/);

    const in1 = input();
    const out1 = new Dense({ "units": 1 }).connect(in1);
    await assert.rejects(gw.model.create(options({ "inputs": [in1], "outputs": [out1], "losses": [] })), /"losses" must be a non-empty array/);
    await assert.rejects(gw.model.create(options({ "inputs": [in1], "outputs": [out1, out1] })), /one loss per output \(2\), but got 1/);
    await assert.rejects(gw.model.create(options({ "inputs": [in1], "outputs": [out1], "lossWeights": [1, 2] })), /"lossWeights" needs one number per loss/);
    await assert.rejects(gw.model.create(options({ "inputs": [in1], "outputs": [out1], "optimizer": { "learningRate": 1 } })), /"optimizer" must be an optimizer/);
    await assert.rejects(gw.model.create(options({ "inputs": [in1], "outputs": [out1], "metrics": [new gw.metrics.PSNR({ "output": 3 })] })), /measures output 3, but the model has 1 output/);
    await assert.rejects(gw.model.create(options({ "inputs": [in1], "outputs": [out1], "resources": ["nope"] })), /Unknown resource "nope"/);

    const twinA = new Dense({ "units": 1, "name": "same_name" }).connect(in1);
    const twinB = new Dense({ "units": 1, "name": "same_name" }).connect(twinA);
    await assert.rejects(gw.model.create(options({ "inputs": [in1], "outputs": [twinB] })), /Two layers are named "same_name"/);

    const scalar = new Input({ "shape": [] });
    await assert.rejects(gw.model.create(options({ "inputs": [scalar], "outputs": [new Dense({ "units": 1, "name": "needs_axis" }).connect(scalar)] })), /"needs_axis" needs an input with at least one dimension besides the batch/);

    class Silent extends Layer {}
    const in2 = input();
    await assert.rejects(gw.model.create(options({ "inputs": [in2], "outputs": [new Silent({ "name": "silent" }).connect(in2)] })), /"silent" does not implement call/);

    // A layer belongs to one model.
    const in3 = input();
    const out3 = new Dense({ "units": 1, "name": "used_once" }).connect(in3);
    const model = await gw.model.create(options({ "inputs": [in3], "outputs": [out3] }));
    await assert.rejects(gw.model.create(options({ "inputs": [in3], "outputs": [out3] })), /already part of another model/);
    await model.dispose();
});

test("layers check how they are wired and configured", () => {
    const input = new Input({ "shape": [2] });
    const dense = new Dense({ "units": 1 }).connect(input);
    assert.throws(() => dense.connect(input), /already connected.*use share\(\)/);
    assert.throws(() => input.connect(dense), /cannot also be connected/);
    assert.throws(() => new Dense({ "units": 1 }).connect(), /needs at least one source/);
    assert.throws(() => new Dense({ "units": 1 }).connect("input"), /must be a layer or layer.output\(index\)/);
    assert.throws(() => new Dense({ "units": 0 }), /"units" must be a positive integer/);
    assert.throws(() => new Dense({ "units": 1, "activation": "nope" }), /Unknown activation "nope".*relu/);
    assert.throws(() => new Dense({ "units": 1, "kernelInitializer": "heNormal" }), /"kernelInitializer" must be an initializer/);
    assert.throws(() => new Input(), /needs a "shape"/);
    assert.throws(() => new Dense({ "units": 1, "name": "a/b" }), /without "\/"/);
    assert.throws(() => dense.addVariable("extra", [1]), /only be called inside build\(\)/);
    assert.throws(() => gw.activations.define("relu", (x) => x), /already defined/);
    assert.deepEqual(dense.output(1), { "layer": dense, "index": 1 });
    assert.match(dense.name, /^dense_\d+$/);
    assert.match(input.name, /^input_\d+$/);
});

test("data that does not fit the model is reported in the model's terms", async () => {
    const input = new Input({ "shape": [2], "name": "features" });
    const output = new Dense({ "units": 1 }).connect(input);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam()
    });
    const before = gw.memory();

    await assert.rejects(model.fit(arrayDataset([{ "x": [1, 2, 3], "y": [1] }]), { "epochs": 1 }), /Model input "features" expects shape \[batch, 2\].*but the data has \[1, 3\]/);
    await assert.rejects(model.fit(arrayDataset([{ "x": [1, 2], "y": [1, 2] }]), { "epochs": 1 }), /The target for model output 0 \("y"\) expects shape \[batch, 1\]/);
    await assert.rejects(model.fit(arrayDataset([]), { "epochs": 1 }), /produced no batches/);
    await assert.rejects(model.fit([], { "epochs": 1 }), /needs a gw.data.Dataset/);
    await assert.rejects(model.fit(arrayDataset([{ "x": [1, 2], "y": [1] }]), {}), /"epochs": a positive integer/);

    using wrong = new Tensor([1, 2, 3], [1, 3]);
    await assert.rejects(model.predict(wrong), /Model input "features" expects shape \[batch, 2\].*but the data has \[1, 3\]/);
    await assert.rejects(model.predict("no tensor"), /Model input "features" needs a Tensor/);
    await assert.rejects(model.predict([wrong, wrong]), /needs 1 input tensor\(s\), but got 2/);

    // Failed calls do not leak tensors (only "wrong" is new).
    assert.equal(gw.memory().tensors, before.tensors + 1);

    await model.dispose();
    await model.dispose();
    await assert.rejects(model.predict(wrong), /has been disposed/);
});

test("compile.fallback names another resource of this instance", async () => {
    const create = (resources, compile) => {
        const input = new Input({ "shape": [1] });
        return gw.model.create({
            "inputs": [input], resources, compile,
            "outputs": [new Dense({ "units": 1 }).connect(input)],
            "losses": [new gw.losses.MeanSquaredError()],
            "optimizer": new gw.optimizers.Adam()
        });
    };
    // A CPU backend has a kernel for every op: a fallback of any backend changes nothing there.
    const wasm = await gw.backend.addResource({ "backend": "wasm" });
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const model = await create([cpu], { "fallback": `resource:${wasm}` });
    assert.deepEqual(model.diagnostics().filter((diagnostic) => diagnostic.code === "op-on-fallback"), []);
    await model.dispose();
    // In a model on several resources, the fallback may be one of them, which runs without one.
    const both = await create([cpu, wasm], { "fallback": `resource:${wasm}` });
    assert.equal(both.plan(wasm).nodes.length > 0, true);
    await both.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(wasm);
});

test("backend resources", async () => {
    assert.equal(await gw.backend.isAvailable("js"), true);
    assert.equal(await gw.backend.isAvailable("metal"), false);
    // Depends on the machine: a GPU, and in Node the "webgpu" package, or CUDA or Vulkan (Node
    // 26.9 or later) on a GPU that "auto" takes them on. "auto" passes over WebGPU on an adapter
    // that runs on the CPU (lavapipe, SwiftShader), which is still available by name.
    const gpu = await gw.backend.isAvailable("webgpu");
    const native = await cuda.isAvailable({ "auto": true }) ? "cuda" : (await vulkan.isAvailable({ "auto": true }) ? "vulkan" : null);
    const fastest = native ?? (await webgpu.isAvailable({ "auto": true }) ? "webgpu" : "wasm");

    // "auto" takes the fastest backend available: a GPU, or the CPU in WebAssembly.
    const chosen = await gw.backend.addResource({ "backend": "auto" });
    const named = await gw.backend.addResource({ "id": "mine", "backend": "js" });
    assert.equal(named, "mine");
    const listed = gw.backend.listResources();
    assert.deepEqual(listed.find((resource) => resource.id === chosen).backend, fastest);
    assert.ok(listed.find((resource) => resource.id === "mine").dtypes.includes("float32"));

    await assert.rejects(gw.backend.addResource({ "id": "mine", "backend": "js" }), /already exists/);
    // Without asking every backend, which would load the GPU's runtime.
    await assert.rejects(gw.backend.addResource({ "backend": "metal" }), /Backend "metal" is not in this version of GradWeaver, whose backends are cuda, vulkan, webgpu, webgl2, webgl, wasm, js, remote\./);
    await assert.rejects(gw.backend.addResource({}), /needs a "backend"/);
    await assert.rejects(gw.backend.removeResource("unknown"), /Unknown resource/);
    // GPUs to choose from (the device option): none for a CPU backend or an unknown name; for
    // "webgpu", those of this machine (cases/webgpu/device.js chooses them).
    assert.deepEqual(await gw.backend.listDevices("js"), []);
    assert.deepEqual(await gw.backend.listDevices("metal"), []);
    assert.equal((await gw.backend.listDevices("webgpu")).length > 0, gpu);

    // A model whose resource was removed can no longer run.
    const input = new Input({ "shape": [1] });
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [new Dense({ "units": 1 }).connect(input)],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam(),
        "resources": ["mine"]
    });
    await gw.backend.removeResource("mine");
    using probe = new Tensor([1], [1, 1]);
    await assert.rejects(model.predict(probe), (error) => error instanceof gw.errors.ResourceLostError && error.resource === "mine");
    // It can still be disposed, also by "await using".
    await model.dispose();
    await gw.backend.removeResource(chosen);
});

test("options of losses, metrics and optimizers are validated", () => {
    assert.throws(() => new gw.optimizers.Adam({ "learningRate": -1 }), /"learningRate"/);
    assert.throws(() => new gw.optimizers.Adam({ "beta1": 1 }), /"beta1"/);
    assert.throws(() => new gw.optimizers.Adam({ "epsilon": 0 }), /"epsilon"/);
    assert.throws(() => new gw.optimizers.Adam({ "clipNorm": 0 }), /"clipNorm"/);
    assert.throws(() => new gw.optimizers.Adam({ "learningRate": () => NaN }).learningRateAt(3), /learning rate for step 3 is NaN/);
    for (const weightDecay of [-0.1, NaN, Infinity, "0.1", null, [0.1]]) {
        assert.throws(() => new gw.optimizers.AdamW({ weightDecay }), /"weightDecay" must be a non-negative finite number/);
    }
    assert.equal(new gw.optimizers.AdamW().weightDecay, 0.004);
    assert.equal(new gw.optimizers.AdamW({ "weightDecay": 0 }).weightDecay, 0);
    // AdamW is Adam with a decay: Adam's options are checked as Adam checks them.
    assert.ok(new gw.optimizers.AdamW() instanceof gw.optimizers.Adam);
    assert.throws(() => new gw.optimizers.AdamW({ "beta2": 1 }), /"beta2"/);
    assert.throws(() => new gw.optimizers.AdamW({ "clipNorm": -1 }), /"clipNorm"/);
    assert.throws(() => new gw.optimizers.AdamW(null), /Optimizer options must be an object/);
    assert.throws(() => new gw.metrics.PSNR({ "output": -1 }), /"output"/);
    assert.throws(() => new gw.metrics.PSNR({ "maxValue": 0 }), /"maxValue"/);
    assert.match(new gw.losses.MeanSquaredError().name, /^meanSquaredError_\d+$/);
    assert.equal(new gw.losses.MeanSquaredError({ "name": "mse" }).name, "mse");
    assert.match(new gw.metrics.PSNR().name, /^psnr_\d+$/);
});

test("the compile options rewrites and fallback are checked, and a model trains the same without rewrites", async () => {
    const make = (compile) => {
        const input = new Input({ "shape": [3] });
        const hidden = new Dense({ "units": 4, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const output = new Dense({ "units": 1, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), compile });
    };
    await assert.rejects(make({ "rewrites": "no" }), /"compile.rewrites" must be true or false/);
    await assert.rejects(make({ "fusion": 0 }), /"compile.fusion" must be true or false/);
    await assert.rejects(make({ "fallback": "cpu" }), /"compile.fallback" must be "error" or "resource:<id>"/);
    await assert.rejects(make({ "fallback": "resource:nowhere" }), /Unknown resource "nowhere"/);
    // A "js" model has a kernel for every op: a fallback to a "js" resource changes nothing.
    const cpu = await gw.backend.addResource({ "id": "fallback-cpu", "backend": "js" });
    const dataset = new Dataset(async (value) => ({ "x": new Tensor([value, -value, value / 2], [3]), "y": new Tensor([value * 2 - 1], [1]) }), { "batch": 4 });
    dataset.add(0.1, 0.5, -0.3, 0.9, -0.7, 0.2, 0.4, -0.1);
    const histories = [];
    for (const compile of [{}, { "rewrites": false }, { "fallback": `resource:${cpu}` }]) {
        const model = await make(compile);
        assert.equal(model.plan().nodes.some((node) => node.op === "dense"), compile.rewrites !== false);
        histories.push(await model.fit(dataset, { "epochs": 3 }));
        await model.dispose();
    }
    // The rewrites change how the steps are computed, never the results.
    assert.deepEqual(histories[1], histories[0]);
    assert.deepEqual(histories[2], histories[0]);
    await gw.backend.removeResource(cpu);
});
