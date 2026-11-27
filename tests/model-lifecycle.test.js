// The life of a model: creating it (and failing to), calls made during training, stopping,
// disposing, memory, and repeatability.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";
import { assertClose } from "./helpers.js";

const { Tensor, Dataset } = gw.data;
const { Input, Dense, Layer } = gw.layers;

// A dataset over definitions that already hold their values: { x: number[], y: number[] }.
function arrayDataset(samples, options = {}) {
    const dataset = new Dataset(async (sample) => ({
        "x": new Tensor(sample.x, [sample.x.length]),
        "y": new Tensor(sample.y, [sample.y.length])
    }), options);
    dataset.add(...samples);
    return dataset;
}

// Samples of y = 2x + 1.
const line = (count) => Array.from({ "length": count }, (_, index) => ({ "x": [index / count], "y": [2 * index / count + 1] }));

// A one-input, one-output model. `options` go to model.create().
async function lineModel(options = {}) {
    const input = new Input({ "shape": [1] });
    const output = new Dense({ "units": 1 }).connect(input);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }),
        ...options
    });
    return { model, input, output };
}

async function predictOne(model, x = 1) {
    using probe = new Tensor([x], [1, 1]);
    const result = await model.predict(probe);
    const [value] = await result.data();
    result.dispose();
    return value;
}

// --- Creating ---------------------------------------------------------------------------------

test("layers can be used again after model.create() failed", async () => {
    class ScalarLoss extends gw.losses.Loss {
        call(yTrue, yPred, ops) {
            return ops.reduceMean(ops.sub(yPred, yTrue));
        }
    }
    const input = new Input({ "shape": [2] });
    const output = new Dense({ "units": 1 }).connect(input);
    const options = { "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };

    await assert.rejects(gw.model.create({ ...options, "losses": [new ScalarLoss()] }), /must return one value per sample/);
    await assert.rejects(gw.model.create({ ...options, "compile": { "kernels": { "matmul": "nope" } } }), /Kernel "nope" cannot run op "matmul"/);
    const model = await gw.model.create(options);

    // While the model exists, its layers belong to it; when it is disposed, they are free.
    await assert.rejects(gw.model.create(options), /already part of another model.*dispose the other model first/);
    await model.dispose();
    const second = await gw.model.create({ ...options, "optimizer": new gw.optimizers.Adam() });
    await second.dispose();
});

test("wrong input to model.create() and to layers is named", async () => {
    const input = new Input({ "shape": [1] });
    const output = new Dense({ "units": 1 }).connect(input);
    const options = { "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };

    await assert.rejects(gw.model.create(), /options of model.create\(\) must be an object/);
    await assert.rejects(gw.model.create(null), /options of model.create\(\) must be an object/);
    await assert.rejects(gw.model.create({ ...options, "losses": ["mse"] }), /every loss must be a gw.losses.Loss/);
    await assert.rejects(gw.model.create({ ...options, "losses": [] }), /"losses" must be a non-empty array/);
    await assert.rejects(gw.model.create({ ...options, "outputs": [{ "layer": output, "index": -1 }] }), /every output must be a layer or layer.output\(index\)/);
    await assert.rejects(gw.model.create({ ...options, "compile": 5 }), /"compile" must be an object/);
    assert.throws(() => new gw.model.Model(), /created with gw.model.create\(\)/);

    assert.throws(() => new Layer(null), /Layer options must be an object/);
    assert.throws(() => output.share(null), /share\(\) options must be an object/);
    assert.throws(() => output.share({ "name": "a/b" }), /without "\/"/);
    assert.throws(() => new gw.optimizers.Adam(null), /Optimizer options must be an object/);
    assert.throws(() => new gw.metrics.PSNR(null), /Metric options must be an object/);
    assert.throws(() => new gw.losses.MeanSquaredError(null), /Loss options must be an object/);

    // Nothing above took the layers.
    const model = await gw.model.create(options);
    await assert.rejects(model.fit(arrayDataset(line(2)), { "epochs": 1, "callbacks": 5 }), /"callbacks" must be an object/);
    await assert.rejects(model.fit(arrayDataset(line(2)), null), /options of fit\(\) must be an object/);
    // No callbacks is fine, however it is said.
    assert.equal((await model.fit(arrayDataset(line(2)), { "epochs": 1, "callbacks": null })).length, 1);
    await model.dispose();
});

test("a built-in layer does not silently ignore a second source", async () => {
    const a = new Input({ "shape": [1] });
    const b = new Input({ "shape": [1] });
    const both = new Dense({ "units": 1, "name": "both" }).connect(a, b);
    await assert.rejects(gw.model.create({
        "inputs": [a, b],
        "outputs": [both],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam()
    }), /Layer "both" takes 1 input\(s\), but 2 are connected to it/);
});

test("two calls of model.create() at the same time share the default resource", async () => {
    const [first, second] = await Promise.all([lineModel(), lineModel()]);
    assert.equal(gw.backend.listResources().filter((resource) => resource.id === "js").length, 1);
    await first.model.dispose();
    await second.model.dispose();

    const results = await Promise.allSettled([
        gw.backend.addResource({ "id": "twice", "backend": "js" }),
        gw.backend.addResource({ "id": "twice", "backend": "js" })
    ]);
    assert.deepEqual(results.map((result) => result.status), ["fulfilled", "rejected"]);
    assert.match(results[1].reason.message, /already exists/);
    await gw.backend.removeResource("twice");
});

// --- Calls during training --------------------------------------------------------------------

test("evaluating inside a callback leaves the training metrics of the epoch alone", async () => {
    const metricsOf = async (callbacks) => {
        const { model } = await lineModel({ "metrics": [new gw.metrics.PSNR()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0 }) });
        const validation = arrayDataset([{ "x": [5], "y": [-40] }]);
        const [logs] = await model.fit(arrayDataset(line(8), { "batch": 2 }), { "epochs": 1, "callbacks": callbacks(model, validation) });
        await model.dispose();
        return logs.metrics.train[0];
    };
    const alone = await metricsOf(() => ({}));
    let nested = 0;
    const withEvaluate = await metricsOf((model, validation) => ({
        "onBatchEnd": async () => {
            const logs = await model.evaluate(validation);
            nested = logs.metrics[0];
        }
    }));
    // The learning rate is 0 and the layers are seeded by position, so both models are equal.
    assert.equal(withEvaluate, alone);
    assert.notEqual(nested, alone);
});

test("disposing the model in a callback ends fit() cleanly and frees everything", async () => {
    const before = gw.memory();
    const { model } = await lineModel();
    let batches = 0;
    const history = await model.fit(arrayDataset(line(8), { "batch": 2 }), {
        "epochs": 5,
        "callbacks": {
            "onBatchEnd": async () => {
                batches++;
                if (batches === 6) {
                    await model.dispose();
                }
            }
        }
    });
    assert.equal(batches, 6);
    assert.equal(history.length, 1);   // the second epoch was not finished
    await assert.rejects(model.evaluate(arrayDataset(line(2))), /has been disposed/);
    assert.throws(() => model.plan(), /has been disposed/);
    await model.dispose();
    assert.deepEqual(gw.memory(), before);
});

test("a signal that is already aborted trains nothing", async () => {
    const { model } = await lineModel();
    const start = await predictOne(model);
    let calls = 0;
    const history = await model.fit(arrayDataset(line(4)), {
        "epochs": 3,
        "signal": AbortSignal.abort(),
        "callbacks": { "onBatchEnd": () => calls++ }
    });
    assert.deepEqual(history, []);
    assert.equal(calls, 0);
    assert.equal(await predictOne(model), start);
    await model.dispose();
});

test("an epoch whose steps have all run counts, even if the signal came during the last one", async () => {
    const { model } = await lineModel();
    const stop = new AbortController();
    const history = await model.fit(arrayDataset(line(6), { "batch": 2 }), {
        "epochs": 4,
        "signal": stop.signal,
        "callbacks": {
            "onBatchEnd": (batch) => {
                if (batch === 2) {
                    stop.abort();   // the third and last batch of the first epoch
                }
            }
        }
    });
    assert.equal(history.length, 1);

    // In the middle of an epoch, that epoch is not finished.
    const early = new AbortController();
    const partial = await model.fit(arrayDataset(line(6), { "batch": 2 }), {
        "epochs": 4,
        "signal": early.signal,
        "callbacks": { "onBatchEnd": (batch) => batch === 1 && early.abort() }
    });
    assert.deepEqual(partial, []);
    await model.dispose();
});

test("evaluate and predict change neither the weights nor the optimizer", async () => {
    const { model } = await lineModel({ "metrics": [new gw.metrics.PSNR()] });
    const data = arrayDataset(line(8), { "batch": 4 });
    await model.fit(data, { "epochs": 2 });
    const before = await predictOne(model);
    const first = await model.evaluate(data);
    const second = await model.evaluate(data);
    assert.deepEqual(second, first);
    assert.equal(await predictOne(model), before);
    await model.dispose();
});

// --- Memory -----------------------------------------------------------------------------------

test("device memory stays bounded over many batch sizes, and all of it comes back", async () => {
    const before = gw.memory();
    const input = new Input({ "shape": [16] });
    const output = new Dense({ "units": 4 }).connect(input);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam()
    });
    // Looking at the plan allocates nothing.
    assert.ok(model.plan().peakMemory > 0);
    assert.deepEqual(gw.memory(), before);

    let most = 0;
    for (let batch = 1; batch <= 100; batch++) {
        using x = new Tensor(new Float32Array(batch * 16), [batch, 16]);
        (await model.predict(x)).dispose();
        most = Math.max(most, (gw.memory().bytes.js ?? 0) - (before.bytes.js ?? 0));
    }
    // The largest batch needs two buffers of 100 rows of 4 float32 values (the product and
    // the sum with the bias), and the plans of 4 batch sizes are kept. Without a limit, the
    // 100 batch sizes together would hold 50 times as much.
    assert.ok(most <= 4 * 2 * 100 * 4 * 4, `${most} bytes`);
    await model.dispose();
    assert.deepEqual(gw.memory(), before);
});

// --- Repeatability ----------------------------------------------------------------------------

test("the same model with the same seed starts with the same weights", async () => {
    const build = async (name) => {
        const input = new Input({ "shape": [3] });
        const hidden = new Dense({ "units": 4, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 7 }), name }).connect(input);
        const output = new Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 7 }) }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [output],
            "losses": [new gw.losses.MeanSquaredError()],
            "optimizer": new gw.optimizers.Adam()
        });
        using probe = new Tensor([1, -2, 3], [1, 3]);
        const result = await model.predict(probe);
        const values = Array.from(await result.data());
        result.dispose();
        await model.dispose();
        return values;
    };
    // The generated layer names differ ("dense_7", "dense_9", ...); the weights do not.
    const first = await build();
    assert.deepEqual(await build(), first);
    assert.ok(first.some((value) => value !== 0));
    // A layer with a name draws from the stream of that name, wherever it stands.
    const named = await build("encoder");
    assert.deepEqual(await build("encoder"), named);
    assert.notDeepEqual(named, first);
});

test("a shuffled dataset comes in a new order in every epoch, over all calls of fit()", async () => {
    const { model } = await lineModel();
    const seen = [];
    const dataset = new Dataset(async (n) => {
        seen.push(n);
        return { "x": new Tensor([n], [1]), "y": new Tensor([n], [1]) };
    }, { "shuffle": true, "seed": 3 });
    dataset.add(0, 1, 2, 3, 4, 5, 6, 7);

    const orders = [];
    for (let call = 0; call < 3; call++) {
        seen.length = 0;
        await model.fit(dataset, { "epochs": 1 });
        orders.push(seen.join(""));
    }
    assert.equal(new Set(orders).size, 3, orders.join(" "));
    // Evaluation always uses the same order.
    seen.length = 0;
    await model.evaluate(dataset);
    const evaluated = seen.join("");
    seen.length = 0;
    await model.evaluate(dataset);
    assert.equal(seen.join(""), evaluated);
    await model.dispose();
});

// --- The optimizer ----------------------------------------------------------------------------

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
async function weightsAfter(steps, dtype, start, learningRate) {
    const input = new Input({ "shape": [1], dtype });
    const scale = new Scale({ "weightDType": dtype, start }).connect(input);
    assert.equal(scale.steps === undefined, true);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scale],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ learningRate })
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

// Adam as published (Kingma & Ba 2015), for the loss (weight * 1 - 0)^2.
function adamByHand(steps, start, learningRate, { beta1 = 0.9, beta2 = 0.999, epsilon = 1e-7 } = {}) {
    let weight = start;
    let m = 0;
    let v = 0;
    const weights = [];
    for (let t = 1; t <= steps; t++) {
        const gradient = 2 * weight;
        m = beta1 * m + (1 - beta1) * gradient;
        v = beta2 * v + (1 - beta2) * gradient * gradient;
        weight -= learningRate * (m / (1 - beta1 ** t)) / (Math.sqrt(v / (1 - beta2 ** t)) + epsilon);
        weights.push(weight);
    }
    return weights;
}

test("Adam follows the published algorithm, at the precision of the variable", async () => {
    const expected = adamByHand(5, 0.5, 0.1);
    assertClose(await weightsAfter(5, "float64", 0.5, 0.1), expected, 1e-12);
    assertClose(await weightsAfter(5, "float32", 0.5, 0.1), expected, 1e-6);
});

test("Adam trains a float16 variable with small gradients", async () => {
    // The squared gradient (4e-6) is below what float16 can hold next to 1; the averages are
    // kept in float32, so every step still moves the weight by about the learning rate.
    const weights = await weightsAfter(3, "float16", 0.001, 0.0001);
    assertClose(weights, adamByHand(3, 0.001, 0.0001), 0.02);
    assert.ok(weights[2] < weights[1] && weights[1] < weights[0] && weights[2] > 0, weights.join(", "));
});
