// The life of a model: creating it (and failing to), calls made during training, stopping,
// disposing, memory, and repeatability.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { CPU } from "../../helpers/helpers.js";
import { arrayDataset } from "../../helpers/models.js";

const { Tensor, Dataset } = gw.data;
const { Input, Dense, Layer } = gw.layers;

// A dataset over definitions that already hold their values: { x: number[], y: number[] }.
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

test("an option that is none is refused where it is given, not ignored", async () => {
    const input = new Input({ "shape": [1] });
    const output = new Dense({ "units": 1 }).connect(input);
    const options = { "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };
    const unknown = (name) => (error) => error instanceof TypeError && error.message.includes(`there is no option "${name}"`);

    await assert.rejects(gw.model.create({ ...options, "metric": [] }), /The options of model\.create\(\): there is no option "metric"\. The options: inputs, outputs, losses, metrics, lossWeights, sampleWeights, generation, optimizer, phases, resources, compile, distribution\./);
    // A compile option that is not one is unknown; one that is takes only what it takes.
    await assert.rejects(gw.model.create({ ...options, "compile": { "fuson": false } }), (error) => error instanceof TypeError && /"compile": there is no option "fuson"\. The options: kernels, fusion, rewrites, hoisting, fallback, precision, accumulate\./.test(error.message));
    await assert.rejects(gw.model.create({ ...options, "compile": { "accumulate": "float16" } }), /"compile\.accumulate" must be "float64" or "float32"\./);
    await assert.rejects(gw.model.create({ ...options, "compile": { "precision": "int8" } }), /"compile\.precision": .* is not a float dtype\./);

    // Nothing above took the layers.
    const model = await gw.model.create(options);
    const data = arrayDataset(line(2));
    using probe = new Tensor([1], [1, 1]);
    await assert.rejects(model.fit(data, { "epoch": 1 }), unknown("epoch"));
    await assert.rejects(model.fit(data, { "epochs": 1, "callbacks": { "onEpochEnded": () => {} } }), /"callbacks": there is no option "onEpochEnded"\. The options: onEpochEnd, onBatchEnd\./);
    await assert.rejects(model.evaluate(data, { "weight": "master" }), unknown("weight"));
    await assert.rejects(model.predict(probe, { "weight": "master" }), unknown("weight"));
    await assert.rejects(model.export(() => {}, { "quantise": "int8" }), unknown("quantise"));
    await assert.rejects(model.importWeights(new Uint8Array(0), { "strick": false }), unknown("strick"));
    await assert.rejects(gw.model.import(new Uint8Array(0), { "resource": ["x"] }), unknown("resource"));
    // Nothing trained.
    assert.equal((await model.fit(data, { "epochs": 1 })).length, 1);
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

test("a subclass of a built-in layer that overrides call() may take more inputs", async () => {
    class Sum extends Dense {
        call([a, b], ops) {
            return super.call([ops.add(a, b)], ops);
        }
    }
    class Renamed extends Dense {}
    const a = new Input({ "shape": [1] });
    const b = new Input({ "shape": [1] });
    const options = (output) => ({ "inputs": [a, b], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });

    // Without a call() of its own, the subclass runs the call() of Dense, which takes one input.
    await assert.rejects(gw.model.create(options(new Renamed({ "units": 1, "name": "renamed" }).connect(a, b))),
        /Layer "renamed" takes 1 input\(s\), but 2 are connected to it/);
    const model = await gw.model.create(options(new Sum({ "units": 1, "useBias": false }).connect(a, b)));
    using first = new Tensor([1], [1, 1]);
    using second = new Tensor([2], [1, 1]);
    using both = new Tensor([3], [1, 1]);
    using zero = new Tensor([0], [1, 1]);
    const [fromTwo] = await model.predict([first, second]);
    const [fromSum] = await model.predict([both, zero]);
    assert.deepEqual(await fromTwo.data(), await fromSum.data());
    fromTwo.dispose();
    fromSum.dispose();
    await model.dispose();
});

test("two names of one dtype layout can be fed and stacked as each other", async () => {
    const named = new gw.dtypes.Float({ "exponentBits": 4, "mantissaBits": 3, "nan": true });
    assert.equal(named.name, "float8_e4m3_nan");
    const input = new Input({ "shape": [1], "dtype": "fp8_e4m3" });
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [new Dense({ "units": 1 }).connect(input)],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam()
    });
    // Samples of either name go into one batch.
    const dataset = new Dataset(async ({ x, y, dtype }) => ({ "x": new Tensor([x], [1], { dtype }), "y": new Tensor([y], [1]) }), { "batch": 2 });
    dataset.add({ "x": 0.5, "y": 1, "dtype": named }, { "x": 1, "y": 2, "dtype": "fp8_e4m3" });
    assert.equal((await model.fit(dataset, { "epochs": 1 })).length, 1);
    using probe = new Tensor([1], [1, 1], { "dtype": named });
    const result = await model.predict(probe);
    result.dispose();
    await model.dispose();
});

test("two calls of model.create() at the same time share the default resource", async () => {
    const [first, second] = await Promise.all([lineModel(), lineModel()]);
    assert.equal(gw.backend.listResources().filter((resource) => resource.id === CPU.name).length, 1);
    await first.model.dispose();
    await second.model.dispose();

    const results = await Promise.allSettled([
        gw.backend.addResource({ "id": "twice", "backend": "js" }),
        gw.backend.addResource({ "id": "twice", "backend": "js" })
    ]);
    assert.deepEqual(results.map((result) => result.status), ["fulfilled", "rejected"]);
    assert.match(results[1].reason.message, /already exists/);
    await gw.backend.removeResource("twice");

    // With "auto" too, whose backends are asked before the id is taken: the second call is
    // refused, not given an id of another name.
    const chosen = await Promise.allSettled([
        gw.backend.addResource({ "id": "twice", "backend": "auto" }),
        gw.backend.addResource({ "id": "twice", "backend": "auto" })
    ]);
    assert.deepEqual(chosen.map((result) => result.status), ["fulfilled", "rejected"]);
    assert.match(chosen[1].reason.message, /Resource "twice" already exists/);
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

test("an evaluation that outlives the callback it was started from counts only its own batches", async () => {
    // The evaluation waits for its data until training is half done, and is not awaited.
    const measure = async (nested) => {
        const { model } = await lineModel({ "metrics": [new gw.metrics.PSNR()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0 }) });
        let open;
        const gate = new Promise((resolve) => {
            open = resolve;
        });
        const validation = new Dataset(async (sample) => {
            await gate;
            return { "x": new Tensor(sample.x, [1]), "y": new Tensor(sample.y, [1]) };
        });
        validation.add({ "x": [5], "y": [-40] });
        let evaluation = null;
        const [logs] = await model.fit(arrayDataset(line(16), { "batch": 2 }), {
            "epochs": 1,
            "callbacks": {
                "onBatchEnd": (batch) => {
                    if (nested && batch === 0) {
                        evaluation = model.evaluate(validation);
                    }
                    if (batch === 3) {
                        open();
                    }
                }
            }
        });
        const evaluated = nested ? await evaluation : await model.evaluate(validation);
        await model.dispose();
        return { "train": logs.metrics.train[0], "evaluated": evaluated.metrics[0] };
    };
    // The learning rate is 0 and the layers are seeded by position, so both models are equal.
    const alone = await measure(false);
    const nested = await measure(true);
    assert.equal(nested.train, alone.train);
    assert.equal(nested.evaluated, alone.evaluated);
});

test("an evaluation stopped by dispose() rejects instead of resolving to nothing", async () => {
    const { model } = await lineModel();
    let evaluation = null;
    await model.fit(arrayDataset(line(4), { "batch": 2 }), {
        "epochs": 1,
        "callbacks": {
            "onBatchEnd": async (batch) => {
                if (batch === 0) {
                    // It waits for its first batch, and the model is disposed meanwhile.
                    evaluation = model.evaluate(arrayDataset(line(4), { "batch": 2 }));
                    evaluation.catch(() => {});
                    await model.dispose();
                }
            }
        }
    });
    await assert.rejects(evaluation, /This model was disposed during evaluate\(\)/);
});

test("removing the resource during fit() stops it with ResourceLostError", async () => {
    const before = gw.memory();
    const id = await gw.backend.addResource({ "id": "removed-during-fit", "backend": "js" });
    const { model } = await lineModel({ "resources": [id], "metrics": [new gw.metrics.PSNR()] });
    let batches = 0;
    await assert.rejects(model.fit(arrayDataset(line(8), { "batch": 2 }), {
        "epochs": 3,
        "callbacks": {
            "onBatchEnd": async () => {
                batches++;
                await gw.backend.removeResource(id);
            }
        }
    }), (error) => error instanceof gw.errors.ResourceLostError && error.resource === id);
    // No step ran on the memory that went with the resource.
    assert.equal(batches, 1);
    await assert.rejects(model.evaluate(arrayDataset(line(2))), gw.errors.ResourceLostError);
    await model.dispose();
    assert.deepEqual(gw.memory(), before);
});

test("disposing from a callback gives the layers back at once", async () => {
    const before = gw.memory();
    const { model, input, output } = await lineModel();
    let again = null;
    await model.fit(arrayDataset(line(4), { "batch": 2 }), {
        "epochs": 3,
        "callbacks": {
            "onEpochEnd": async () => {
                await model.dispose();
                again = await gw.model.create({
                    "inputs": [input],
                    "outputs": [output],
                    "losses": [new gw.losses.MeanSquaredError()],
                    "optimizer": new gw.optimizers.Adam()
                });
            }
        }
    });
    assert.equal((await again.fit(arrayDataset(line(4)), { "epochs": 1 })).length, 1);
    await again.dispose();
    assert.deepEqual(gw.memory(), before);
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

// On a device with memory of its own (here another instance's resource, over a channel in this
// process), fit() starts a step before the one before it has run. A batch whose data does not
// fit must still stop it before a later batch trains: where its step found out only when it ran,
// the step after it, started meanwhile, trained (on a GPU, under load; on a remote resource,
// always).
test("a batch whose data does not fit stops fit() before a later batch trains, also where steps follow each other", async () => {
    const ends = [];
    ends.push(new gw.backend.Channel({ "send": (bytes) => setImmediate(() => ends[1].receive(bytes)) }));
    ends.push(new gw.backend.Channel({ "send": (bytes) => setImmediate(() => ends[0].receive(bytes)) }));
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    // 8 batches of 4; in the fourth, x has two values instead of one.
    const samples = line(32).map((sample, index) => (Math.floor(index / 4) === 3 ? { ...sample, "x": [...sample.x, 0] } : sample));
    const trained = async (data) => {
        const input = new Input({ "shape": [1] });
        const output = new Dense({ "units": 1, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }), "resources": [remote] });
        const failure = await model.fit(arrayDataset(data, { "batch": 4 }), { "epochs": 1 }).then(() => null, (error) => error);
        const prediction = await predictOne(model);
        await model.dispose();
        return { failure, prediction };
    };
    try {
        const stopped = await trained(samples);
        assert.match(String(stopped.failure?.message), /Model input/);
        assert.equal(stopped.prediction, (await trained(samples.slice(0, 12))).prediction);
    } finally {
        await gw.backend.removeResource(remote);
        await gw.backend.removeResource(offered);
    }
});

// A model whose steps the other instance could not compile closed its replica there, which was
// never opened: the other instance answered with an error, which this one took as the instance
// failing, and the resource was lost for the models after it.
test("a model that fails to compile on another instance's resource leaves the resource working", async () => {
    const ends = [];
    ends.push(new gw.backend.Channel({ "send": (bytes) => setImmediate(() => ends[1].receive(bytes)) }));
    ends.push(new gw.backend.Channel({ "send": (bytes) => setImmediate(() => ends[0].receive(bytes)) }));
    const offered = await gw.backend.addResource({ "backend": CPU.name });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered } });
    const create = (compile) => {
        const input = new Input({ "shape": [1] });
        const output = new Dense({ "units": 1 }).connect(input);
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "resources": [remote], compile });
    };
    try {
        await assert.rejects(create({ "kernels": { "matmul": "js.matmul.nowhere" } }), gw.errors.CompileError);
        const model = await create({});
        assert.equal((await model.fit(arrayDataset(line(8), { "batch": 4 }), { "epochs": 1 })).length, 1);
        await model.dispose();
    } finally {
        await gw.backend.removeResource(remote);
        await gw.backend.removeResource(offered);
    }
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
    // Looking at the plan allocates nothing. (On "wasm", the variables are in the device's
    // memory from the start.)
    const created = gw.memory();
    assert.ok(model.plan().peakMemory > 0);
    assert.deepEqual(gw.memory(), created);

    let most = 0;
    for (let batch = 1; batch <= 100; batch++) {
        using x = new Tensor(new Float32Array(batch * 16), [batch, 16]);
        (await model.predict(x)).dispose();
        most = Math.max(most, (gw.memory().bytes[CPU.name] ?? 0) - (created.bytes[CPU.name] ?? 0));
    }
    // The largest batch needs two buffers of 100 rows of 4 float32 values (the product and
    // the sum with the bias), and the plans of 4 batch sizes are kept. Without a limit, the
    // 100 batch sizes together would hold 50 times as much. On "wasm", each plan also holds a
    // copy of its input batch (100 rows of 16 values), in the memory its kernels read.
    const inputCopy = CPU.name === "wasm" ? 100 * 16 * 4 : 0;
    assert.ok(most <= 4 * (2 * 100 * 4 * 4 + inputCopy), `${most} bytes`);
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

test("no layer name draws the same numbers as an unnamed layer", async () => {
    // Two layers of the same shape and initializer: the unnamed one is at position 1 of the
    // model, and the other has a name that once was what position 1 was seeded by.
    const input = new Input({ "shape": [1] });
    const unnamed = new Dense({ "units": 4, "useBias": false }).connect(input);
    const named = new Dense({ "units": 4, "useBias": false, "name": "layer#1" }).connect(input);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [unnamed, named],
        "losses": [new gw.losses.MeanSquaredError(), new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam()
    });
    using probe = new Tensor([1], [1, 1]);
    const kernels = await model.predict([probe]);
    const [first, second] = await Promise.all(kernels.map((kernel) => kernel.data()));
    kernels.forEach((kernel) => kernel.dispose());
    await model.dispose();
    assert.notDeepEqual(Array.from(first), Array.from(second));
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

test("names that would break a model later are refused where they are given", () => {
    // The model's own parts take these scopes: a layer of that name would pass for one of them.
    for (const name of ["optimizer", "loss:mine", "metric:mine"]) {
        assert.throws(() => new Dense({ name, "units": 1 }), /not "optimizer" or a name that starts with "loss:" or "metric:"/);
    }
    // A saved model's losses and metrics are found again by their names.
    assert.throws(() => new gw.losses.MeanSquaredError({ "name": 5 }), /A loss's name must be a non-empty string/);
    assert.throws(() => new gw.metrics.MeanAbsoluteError({ "name": "" }), /A metric's name must be a non-empty string/);
    assert.equal(new Dense({ "name": "optimizer2", "units": 1 }).name, "optimizer2");
});

// The names of a model's weights, as an object of them.
async function namesOf(model) {
    const tensors = await model.getWeights();
    Object.values(tensors).forEach((tensor) => tensor.dispose());
    return tensors;
}

test("in rounds, an evaluation before any training reads the primary's weights on every resource: a loaded model's, and set ones", async () => {
    const trained = (await lineModel()).model;
    const data = arrayDataset(line(64), { "batch": 8 });
    await trained.fit(data, { "epochs": 2 });
    const expected = await trained.evaluate(data);
    const chunks = [];
    await trained.export((chunk) => chunks.push(chunk));
    const bytes = new Uint8Array(await new Blob(chunks).arrayBuffer());
    const resources = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    // The other resource's replica starts from the layers' own values, until it is given the file's.
    const loaded = await gw.model.import(bytes, { resources, "distribution": "replicas" });
    assert.deepEqual(await loaded.evaluate(data), expected);
    const fresh = (await lineModel({ resources, "distribution": "replicas" })).model;
    const weights = Object.values(await trained.getWeights());
    await fresh.setWeights(Object.fromEntries(Object.keys(await namesOf(fresh)).map((name, index) => [name, weights[index]])));
    weights.forEach((tensor) => tensor.dispose());
    assert.deepEqual(await fresh.evaluate(data), expected);
    using x = new Tensor([0.25, 0.5, 0.75, 1], [4, 1]);
    const [here, there] = [await trained.predict(x), await fresh.predict(x)];
    assert.deepEqual(await there.data(), await here.data());
    [here, there].forEach((tensor) => tensor.dispose());
    await Promise.all([trained, loaded, fresh].map((model) => model.dispose()));
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});
