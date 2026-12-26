// Saving and loading models: Model.export(), gw.model.import() and Model.importWeights(), and the
// file format behind them (src/model/file/). A loaded model must compute exactly what the
// saved one did, and a checkpoint must resume training exactly where it stopped.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { optimizerFromSettings, optimizerSettings } from "../../../src/optimizers/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { exportBytes as bytesOf } from "../../helpers/models.js";

const { Tensor, Dataset } = gw.data;
const { Input, Dense, Layer } = gw.layers;

// Collects what export() writes into one Uint8Array.
const exportBytes = (model, options) => bytesOf(model, options, (chunk, file) => {
    assert.equal(file, "model.gw");
    assert.ok(chunk instanceof Uint8Array);
});

// The parts of a model file: its header and the values after it.
function splitFile(bytes) {
    const length = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + length)));
    return { header, "data": bytes.slice(12 + length) };
}

function joinFile(header, data) {
    const text = new TextEncoder().encode(JSON.stringify(header));
    const bytes = new Uint8Array(12 + text.length + data.length);
    bytes.set(new TextEncoder().encode("GWMODEL\n"));
    new DataView(bytes.buffer).setUint32(8, text.length, true);
    bytes.set(text, 12);
    bytes.set(data, 12 + text.length);
    return bytes;
}

async function predictValues(model, values, options) {
    const input = new Tensor(values, [values.length / 4, 4]);
    const output = await model.predict(input, options);
    const result = Array.from(await output.data());
    input.dispose();
    output.dispose();
    return result;
}

const PROBE = [0.1, -0.2, 0.3, 0.4, 1, 2, -3, 0.5];

// A dataset of 20 samples of 4 inputs and 2 targets, shuffled.
function makeDataset() {
    const dataset = new Dataset(async (index) => ({
        "x": new Tensor(Array.from({ "length": 4 }, (_, j) => Math.sin(index * 3 + j)), [4]),
        "y": new Tensor([Math.cos(index), (index % 3) / 3], [2])
    }), { "batch": 5, "shuffle": true, "seed": 7 });
    dataset.add(...Array.from({ "length": 20 }, (_, index) => index));
    return dataset;
}

function makeModel({ learningRate = 0.01, dtype = "float32", metrics = [new gw.metrics.PSNR()], optimizer = new gw.optimizers.Adam({ learningRate }) } = {}) {
    const input = new Input({ "shape": [4], "name": "in" });
    const hidden = new Dense({ "units": 6, "activation": "relu", "name": "hidden", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(input);
    const narrow = new NarrowDense({ "name": "narrow", dtype }).connect(hidden);
    return gw.model.create({
        "inputs": [input],
        "outputs": [narrow],
        "losses": [new gw.losses.MeanSquaredError()],
        metrics,
        optimizer
    });
}

// A dense layer without bias, whose weights may be of a narrow dtype.
class NarrowDense extends Layer {
    constructor(options) {
        super(options);
        this.dtype = options.dtype ?? "float32";
    }

    build([shape]) {
        this.weights = this.addVariable("weights", [shape.at(-1), 2], { "dtype": this.dtype, "initializer": new gw.initializers.HeNormal({ "seed": 4 }) });
    }

    call([x], ops) {
        const weights = ops.read(this.weights);
        return ops.cast(ops.matmul(ops.cast(x, this.dtype), weights), "float32");
    }
}

test("a saved model loads and computes exactly as before; saving it again gives the same bytes", async () => {
    const model = await makeModel();
    const dataset = makeDataset();
    await model.fit(dataset, { "epochs": 2 });
    const bytes = await exportBytes(model);

    const { header } = splitFile(bytes);
    assert.equal(header.format, 1);
    assert.equal(header.version, gw.version);
    assert.deepEqual(header.optimizer, { "type": "adam", "learningRate": 0.01, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-7 });
    assert.equal(header.training, undefined);
    // Only the weights: no optimizer state, no metric accumulators.
    assert.deepEqual(header.variables.map(({ name, role, dtype, shape }) => [name, role, dtype, shape]), [
        ["hidden/kernel", "weight", "float32", [4, 6]],
        ["hidden/bias", "weight", "float32", [6]],
        ["narrow/weights", "weight", "float32", [6, 2]]
    ]);
    // Nothing of the backward pass or the optimizer is saved.
    assert.ok(!header.graph.nodes.some((node) => node.scope === "optimizer"));

    const loaded = await gw.model.import(bytes);
    assert.deepEqual(await predictValues(loaded, PROBE), await predictValues(model, PROBE));
    assert.deepEqual(await loaded.evaluate(dataset), await model.evaluate(dataset));
    assert.deepEqual(await exportBytes(loaded), bytes);
    assert.deepEqual(loaded.diagnostics(), []);
    // The loaded model trains, with the optimizer the file describes.
    await loaded.fit(dataset, { "epochs": 1 });
    assert.notDeepEqual(await predictValues(loaded, PROBE), await predictValues(model, PROBE));
    // A file of an older graph format, without what came later (scaled weights in format 5),
    // means the same.
    assert.equal(header.graph.format, 5);
    for (const format of [3, 4]) {
        const older = await gw.model.import(joinFile({ ...header, "graph": { ...header.graph, format } }, splitFile(bytes).data));
        assert.deepEqual(await predictValues(older, PROBE), await predictValues(model, PROBE));
        await older.dispose();
    }
    await model.dispose();
    await loaded.dispose();
});

test("a checkpoint resumes training exactly where it stopped", async () => {
    const dataset = makeDataset();
    for (const schedule of [false, true]) {
        // A learning rate given as a function cannot be saved: it is given again when loading.
        const learningRate = schedule ? (step) => 0.02 / (1 + step / 10) : 0.01;
        const whole = await makeModel({ learningRate });
        let checkpoint = null;
        const history = await whole.fit(dataset, {
            "epochs": 4,
            "callbacks": {
                "onEpochEnd": async (epoch) => {
                    if (epoch === 1) {
                        checkpoint = await exportBytes(whole, { "optimizer": true });
                    }
                }
            }
        });
        const { header } = splitFile(checkpoint);
        assert.deepEqual(header.training, { "step": 8, "epoch": 2 });
        assert.ok(header.variables.some((entry) => entry.role === "optimizer" && entry.name === "optimizer/step"));

        let resumed;
        if (schedule) {
            assert.equal(header.optimizer, null);
            const untrainable = await gw.model.import(checkpoint);
            await assert.rejects(untrainable.fit(dataset, { "epochs": 1 }), /cannot train: it was loaded without an optimizer/);
            assert.equal((await predictValues(untrainable, PROBE)).length, 4);
            await untrainable.dispose();
            resumed = await gw.model.import(checkpoint, { "optimizer": new gw.optimizers.Adam({ learningRate }) });
        } else {
            resumed = await gw.model.import(checkpoint);
        }
        // The shuffled order, Adam's state and the step count all continue.
        assert.deepEqual(await resumed.fit(dataset, { "epochs": 2 }), history.slice(2));
        assert.deepEqual(await predictValues(resumed, PROBE), await predictValues(whole, PROBE));
        await whole.dispose();
        await resumed.dispose();
    }
});

test("AdamW is saved as its settings, weight decay included, and created again from them", () => {
    const options = { "learningRate": 0.02, "clipNorm": 2, "beta1": 0.8, "beta2": 0.99, "epsilon": 1e-6, "weightDecay": 0.1 };
    const settings = optimizerSettings(new gw.optimizers.AdamW(options));
    assert.deepEqual(settings, { "type": "adamw", ...options });
    assert.deepEqual(optimizerSettings(new gw.optimizers.AdamW()), { "type": "adamw", "learningRate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-7, "weightDecay": 0.004 });
    // As a file holds them: JSON.
    const again = optimizerFromSettings(JSON.parse(JSON.stringify(settings)));
    assert.ok(again instanceof gw.optimizers.AdamW);
    assert.deepEqual(optimizerSettings(again), settings);
    // Settings from a file are checked as the options are.
    assert.throws(() => optimizerFromSettings({ ...settings, "weightDecay": -1 }), /"weightDecay" must be a non-negative finite number/);
    // A subclass of the user's own is not built in, even of AdamW: it is not saved.
    class Mine extends gw.optimizers.AdamW {}
    assert.equal(optimizerSettings(new Mine(options)), null);
});

test("an AdamW checkpoint resumes training exactly where it stopped, with its weight decay and its schedule", async () => {
    const dataset = makeDataset();
    const { InverseTimeDecay } = gw.optimizers.schedules;
    for (const kind of ["number", "function", "schedule"]) {
        // The same rates as a function and as a schedule: the schedule is saved, the function not.
        const learningRate = { "number": 0.01, "function": (step) => 0.02 / (1 + step / 10), "schedule": new InverseTimeDecay({ "initialLearningRate": 0.02, "decaySteps": 10, "decayRate": 1 }) }[kind];
        // float16 weights: the decay applies to their float32 masters, which the checkpoint holds.
        const whole = await makeModel({ "dtype": "float16", "optimizer": new gw.optimizers.AdamW({ learningRate, "weightDecay": 0.05 }) });
        let checkpoint = null;
        const history = await whole.fit(dataset, {
            "epochs": 4,
            "callbacks": {
                "onEpochEnd": async (epoch) => {
                    if (epoch === 1) {
                        checkpoint = await exportBytes(whole, { "optimizer": true });
                    }
                }
            }
        });
        const { header } = splitFile(checkpoint);
        assert.ok(header.variables.some((entry) => entry.role === "master" && entry.name === "narrow/weights"));
        let resumed;
        if (kind === "function") {
            // A learning rate given as a function cannot be saved: the optimizer is given again.
            assert.equal(header.optimizer, null);
            resumed = await gw.model.import(checkpoint, { "optimizer": new gw.optimizers.AdamW({ learningRate, "weightDecay": 0.05 }) });
        } else {
            // Loading creates the AdamW the file describes, with its schedule, which continues
            // from the step the checkpoint counted.
            const rate = kind === "number" ? 0.01 : { "type": "inverseTimeDecay", "initialLearningRate": 0.02, "decaySteps": 10, "decayRate": 1, "staircase": false };
            assert.deepEqual(header.optimizer, { "type": "adamw", "learningRate": rate, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-7, "weightDecay": 0.05 });
            resumed = await gw.model.import(checkpoint);
        }
        assert.deepEqual(await resumed.fit(dataset, { "epochs": 2 }), history.slice(2));
        assert.deepEqual(await predictValues(resumed, PROBE), await predictValues(whole, PROBE));
        assert.deepEqual(await predictValues(resumed, PROBE, { "weights": "master" }), await predictValues(whole, PROBE, { "weights": "master" }));
        await whole.dispose();
        await resumed.dispose();
    }
});

test("a checkpoint of each optimizer resumes training exactly where it stopped, with its state", async () => {
    const dataset = makeDataset();
    const { SGD, RMSprop, Adagrad, Adadelta, Adamax, Nadam, Lion } = gw.optimizers;
    // Each optimizer, the slots it keeps for each variable, and the state it shares among them.
    for (const [make, slots, shared] of [
        [() => new SGD({ "learningRate": 0.05, "momentum": 0.9, "nesterov": true }), ["m"], []],
        [() => new RMSprop({ "learningRate": 0.01, "momentum": 0.5, "centered": true }), ["v", "a", "m"], []],
        [() => new Adagrad({ "learningRate": 0.1, "weightDecay": 0.01 }), ["a"], []],
        [() => new Adadelta({ "learningRate": 0.5 }), ["a", "d"], []],
        [() => new Adamax({ "learningRate": 0.01 }), ["m", "u"], ["optimizer/step"]],
        [() => new Nadam({ "learningRate": 0.01 }), ["m", "v"], ["optimizer/step", "optimizer/momentumProduct"]],
        [() => new Lion({ "learningRate": 0.001, "weightDecay": 0.1 }), ["m"], []]
    ]) {
        // float16 weights: their float32 masters are updated, and saved.
        const whole = await makeModel({ "dtype": "float16", "optimizer": make() });
        let checkpoint = null;
        const history = await whole.fit(dataset, {
            "epochs": 4,
            "callbacks": {
                "onEpochEnd": async (epoch) => {
                    if (epoch === 1) {
                        checkpoint = await exportBytes(whole, { "optimizer": true });
                    }
                }
            }
        });
        const { header } = splitFile(checkpoint);
        assert.deepEqual(header.optimizer, optimizerSettings(make()));
        const saved = header.variables.filter((entry) => entry.role === "optimizer").map((entry) => entry.name);
        const variables = ["hidden/kernel", "hidden/bias", "narrow/weights"];
        for (const variable of variables) {
            assert.deepEqual(saved.filter((name) => name.startsWith(`optimizer/${variable}/`)).sort(), slots.map((slot) => `optimizer/${variable}/${slot}`).sort(), header.optimizer.type);
        }
        // The model calculates in float16, so loss scaling ("auto") keeps its scale and its count too.
        const scaling = ["optimizer/lossScale", "optimizer/lossScaleSteps"];
        assert.deepEqual(saved.filter((name) => !variables.some((variable) => name.startsWith(`optimizer/${variable}/`))).sort(), [...shared, ...scaling].sort(), header.optimizer.type);
        // Loading creates the optimizer the file describes, with its state.
        const resumed = await gw.model.import(checkpoint);
        assert.deepEqual(await resumed.fit(dataset, { "epochs": 2 }), history.slice(2), header.optimizer.type);
        assert.deepEqual(await predictValues(resumed, PROBE, { "weights": "master" }), await predictValues(whole, PROBE, { "weights": "master" }));
        await whole.dispose();
        await resumed.dispose();
    }
});

test("narrow weights are saved narrow; checkpoints add their float32 masters", async () => {
    const dataset = makeDataset();
    const model = await makeModel({ "dtype": "fp8_e4m3" });
    await model.fit(dataset, { "epochs": 2 });
    const plain = await exportBytes(model);
    const checkpoint = await exportBytes(model, { "optimizer": true });

    // fp8 takes one byte per weight.
    const narrow = splitFile(plain).header.variables.find((entry) => entry.name === "narrow/weights");
    assert.deepEqual([narrow.dtype, narrow.byteLength], ["fp8_e4m3", 12]);
    const master = splitFile(checkpoint).header.variables.find((entry) => entry.role === "master");
    assert.deepEqual([master.name, master.dtype, master.byteLength], ["narrow/weights", "float32", 48]);

    // Every forward pass used the fp8 values, so the plain file computes what the model did.
    const fromPlain = await gw.model.import(plain);
    const declared = await predictValues(model, PROBE);
    assert.deepEqual(await predictValues(fromPlain, PROBE), declared);
    // Its masters start from those fp8 values. With masters, this layer's product is float32
    // instead of fp8; rounded to fp8, it is what the model gave.
    using rounded = new Tensor(await predictValues(fromPlain, PROBE, { "weights": "master" }), [4], { "dtype": "fp8_e4m3" });
    assert.deepEqual(Array.from(await rounded.data()), declared);
    // The checkpoint's masters are the model's own.
    const fromCheckpoint = await gw.model.import(checkpoint);
    assert.deepEqual(await predictValues(fromCheckpoint, PROBE, { "weights": "master" }), await predictValues(model, PROBE, { "weights": "master" }));
    assert.ok(fromPlain.diagnostics().some((diagnostic) => diagnostic.code === "master-weights"));
    for (const each of [model, fromPlain, fromCheckpoint]) {
        await each.dispose();
    }
});

test("a checkpoint's master is the weight's starting value wherever the file lists it", async () => {
    const model = await makeModel({ "dtype": "fp8_e4m3" });
    await model.fit(makeDataset(), { "epochs": 2 });
    const { header, data } = splitFile(await exportBytes(model, { "optimizer": true }));
    // The same file with the master first, before the rounded weight it was saved with.
    const master = header.variables.find((entry) => entry.role === "master");
    const reordered = [master, ...header.variables.filter((entry) => entry !== master)];
    const moved = new Uint8Array(data.length);
    let offset = 0;
    const variables = reordered.map((entry) => {
        moved.set(data.subarray(entry.offset, entry.offset + entry.byteLength), offset);
        offset += entry.byteLength;
        return { ...entry, "offset": offset - entry.byteLength };
    });
    assert.equal(variables[0].role, "master");
    const loaded = await gw.model.import(joinFile({ ...header, variables }, moved));
    // The master as it was, not the fp8 weight widened.
    assert.deepEqual(await predictValues(loaded, PROBE, { "weights": "master" }), await predictValues(model, PROBE, { "weights": "master" }));
    assert.notDeepEqual(await predictValues(model, PROBE, { "weights": "master" }), await predictValues(model, PROBE));
    await model.dispose();
    await loaded.dispose();
});

test("losses, loss weights, metrics and the optimizer can be replaced when loading", async () => {
    const dataset = makeDataset();
    const model = await makeModel();
    await model.fit(dataset, { "epochs": 1 });
    const bytes = await exportBytes(model);
    const saved = await model.evaluate(dataset);

    class MeanAbsoluteError extends gw.losses.Loss {
        call(yTrue, yPred, ops) {
            return ops.reduceMean(ops.abs(ops.sub(yTrue, yPred)), [1]);
        }
    }
    const replaced = await gw.model.import(bytes, {
        "losses": [new MeanAbsoluteError()],
        "lossWeights": [0.5],
        "metrics": [new gw.metrics.PSNR({ "maxValue": 2 }), new gw.metrics.PSNR()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.1 })
    });
    const evaluation = await replaced.evaluate(dataset);
    assert.equal(evaluation.metrics.length, 2);
    // PSNR with twice the peak value is 20 log10(2) dB higher; the same peak gives the same.
    assertClose([evaluation.metrics[0] - evaluation.metrics[1]], [20 * Math.log10(2)], 1e-9);
    assertClose([evaluation.metrics[1]], saved.metrics, 1e-12);
    assert.notDeepEqual(evaluation.losses, saved.losses);
    await replaced.fit(dataset, { "epochs": 1 });

    await assert.rejects(gw.model.import(bytes, { "losses": [] }), /"losses" needs one gw.losses.Loss per output \(1\)/);
    await assert.rejects(gw.model.import(bytes, { "lossWeights": [1, 2] }), /"lossWeights" needs one number per loss \(1\)/);
    await assert.rejects(gw.model.import(bytes, { "metrics": [{}] }), /"metrics" must be an array/);
    await assert.rejects(gw.model.import(bytes, { "optimizer": {} }), /"optimizer" must be an optimizer/);
    await model.dispose();
    await replaced.dispose();
});

test("importWeights() copies weights by name, for fine-tuning", async () => {
    const dataset = makeDataset();
    const trained = await makeModel();
    await trained.fit(dataset, { "epochs": 2 });
    const bytes = await exportBytes(trained, { "optimizer": true });

    // The same architecture computes the same once it has the weights.
    const twin = await makeModel();
    await twin.importWeights(bytes);
    assert.deepEqual(await predictValues(twin, PROBE), await predictValues(trained, PROBE));

    // A new head: the hidden layer's weights match, the head's do not.
    const input = new Input({ "shape": [4] });
    const hidden = new Dense({ "units": 6, "activation": "relu", "name": "hidden", "trainable": false }).connect(input);
    const head = new Dense({ "units": 3, "name": "head" }).connect(hidden);
    const fineTuned = await gw.model.create({ "inputs": [input], "outputs": [head], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    await assert.rejects(fineTuned.importWeights(bytes), /Not in the file: head\/kernel, head\/bias\. Not in this model: narrow\/weights\. Pass \{ strict: false \}/);
    await fineTuned.importWeights(bytes, { "strict": false });

    const wrongShape = new Input({ "shape": [4] });
    const wide = await gw.model.create({
        "inputs": [wrongShape],
        "outputs": [new Dense({ "units": 7, "name": "hidden" }).connect(wrongShape)],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam()
    });
    await assert.rejects(wide.importWeights(bytes, { "strict": false }), /variable "hidden\/kernel" has shape \[4, 6\] in the file, but \[4, 7\] in this model/);
    await assert.rejects(wide.importWeights(bytes, { "strict": "no" }), /"strict" must be true or false/);
    for (const each of [trained, twin, fineTuned, wide]) {
        await each.dispose();
    }
});

test("a loaded model needs no layer objects, and reads every kind of source", async () => {
    const model = await makeModel();
    const bytes = await exportBytes(model);
    const expected = await predictValues(model, PROBE);
    await model.dispose();

    const chunksOf = (size) => Array.from({ "length": Math.ceil(bytes.length / size) }, (_, index) => bytes.slice(index * size, (index + 1) * size));
    const sources = [
        bytes,
        // A stream, as fetch() gives one.
        new ReadableStream({
            start(controller) {
                chunksOf(1000).forEach((chunk) => controller.enqueue(chunk));
                controller.close();
            }
        }),
        // Small chunks, as a file stream might give them.
        (async function* chunks() {
            yield* chunksOf(7);
        })()
    ];
    for (const source of sources) {
        const loaded = await gw.model.import(source);
        assert.deepEqual(await predictValues(loaded, PROBE), expected);
        await loaded.dispose();
    }
    await assert.rejects(gw.model.import("model.gw"), /read from a Uint8Array, a Blob, a ReadableStream or an async iterable/);
    await assert.rejects(gw.model.import((async function* strings() {
        yield "GWMODEL";
    })()), /read as Uint8Array chunks/);
});

test("export() waits for its callback, and checks its options", async () => {
    const model = await makeModel();
    const order = [];
    await model.export(async (chunk) => {
        order.push(chunk.length);
        await new Promise((resolve) => setTimeout(resolve, 1));
    });
    assert.ok(order.length >= 2);
    await assert.rejects(model.export(), /export\(\) needs a callback/);
    await assert.rejects(model.export(() => {}, { "format": "savedmodel" }), /"format" must be "gradweaver", "pytorch", "onnx", "keras" or "tfjs"/);
    await assert.rejects(model.export(() => {}, { "format": "pytorch", "optimizer": true }), /a checkpoint \(optimizer: true\) is a GradWeaver file/);
    await assert.rejects(model.export(() => {}, { "optimizer": "yes" }), /"optimizer" must be true or false/);
    // A callback that fails stops the export.
    await assert.rejects(model.export(() => {
        throw new Error("disk full");
    }), /disk full/);
    await model.dispose();
});

test("export with quantize: matrices as int8 or int4 codes with a scale per channel, which a loaded model dequantizes", async () => {
    const model = await makeModel();
    const dataset = makeDataset();
    await model.fit(dataset, { "epochs": 2 });
    const plain = splitFile(await exportBytes(model));
    const entryOf = (file, name) => file.header.variables.find((entry) => entry.name === name);
    const valuesOf = (file, name, type) => {
        const { offset, byteLength } = entryOf(file, name);
        return new type(file.data.buffer.slice(offset, offset + byteLength));
    };
    const expected = await predictValues(model, PROBE);
    for (const [quantize, size, tolerance] of [["int8", 92, 0.02], ["int4", 74, 0.25]]) {
        const bytes = await exportBytes(model, { quantize });
        const file = splitFile(bytes);
        // The matrices become codes and scales; the bias stays as it is.
        assert.deepEqual(file.header.variables.map(({ name, role, dtype, shape }) => [name, role, dtype, shape]), [
            ["hidden/kernel/codes", "weight", quantize, [4, 6]],
            ["hidden/kernel/scale", "weight", "float32", [6]],
            ["hidden/bias", "weight", "float32", [6]],
            ["narrow/weights/codes", "weight", quantize, [6, 2]],
            ["narrow/weights/scale", "weight", "float32", [2]]
        ]);
        // 96 + 48 bytes of matrices become 24 + 12 (int8) or 12 + 6 (int4), plus 32 of scales.
        assert.equal(plain.data.length, 168);
        assert.equal(file.data.length, size);
        // Every read of a matrix became a dequantize of its codes and scale, in the layer's scope.
        const { nodes } = file.header.graph;
        assert.ok(!nodes.some((node) => node.op === "read" && ["hidden/kernel", "narrow/weights"].includes(node.attrs.variable)));
        const dequantized = nodes.filter((node) => node.op === "dequantize");
        assert.ok(dequantized.length >= 2 && dequantized.every((node) => ["hidden", "narrow"].includes(node.scope)));
        if (quantize === "int8") {
            // Per column, the scale is the largest magnitude over 127, whose code is 127 or -127,
            // and every value is within half a scale of what its code stands for.
            const weights = valuesOf(plain, "hidden/kernel", Float32Array);
            const codes = valuesOf(file, "hidden/kernel/codes", Int8Array);
            const scales = valuesOf(file, "hidden/kernel/scale", Float32Array);
            for (let column = 0; column < 6; column++) {
                const magnitudes = [0, 1, 2, 3].map((row) => Math.abs(weights[row * 6 + column]));
                assert.equal(scales[column], Math.fround(Math.max(...magnitudes) / 127));
                assert.equal(Math.abs(codes[magnitudes.indexOf(Math.max(...magnitudes)) * 6 + column]), 127);
                for (let row = 0; row < 4; row++) {
                    assert.ok(Math.abs(weights[row * 6 + column] - codes[row * 6 + column] * scales[column]) <= scales[column] * 0.5001);
                }
            }
        }
        const loaded = await gw.model.import(bytes);
        assertClose(await predictValues(loaded, PROBE), expected, tolerance);
        // Saved again, with or without quantize, it is the same file: nothing is left to quantize.
        assert.deepEqual(await exportBytes(loaded), bytes);
        assert.deepEqual(await exportBytes(loaded, { quantize }), bytes);
        // The codes are not trained; the bias is.
        const before = await predictValues(loaded, PROBE);
        await loaded.fit(dataset, { "epochs": 1 });
        assert.notDeepEqual(await predictValues(loaded, PROBE), before);
        assert.deepEqual(valuesOf(splitFile(await exportBytes(loaded)), "hidden/kernel/codes", Uint8Array), valuesOf(file, "hidden/kernel/codes", Uint8Array));
        await loaded.dispose();
    }
    await model.dispose();

    // Narrow weights, which have masters, are saved as they are.
    const narrow = await makeModel({ "dtype": "fp8_e4m3" });
    const names = splitFile(await exportBytes(narrow, { "quantize": "int8" })).header.variables.map(({ name, dtype }) => `${name}:${dtype}`);
    assert.deepEqual(names, ["hidden/kernel/codes:int8", "hidden/kernel/scale:float32", "hidden/bias:float32", "narrow/weights:fp8_e4m3"]);
    await assert.rejects(narrow.export(() => {}, { "quantize": "int2" }), /"quantize" must be "int8" or "int4"/);
    await assert.rejects(narrow.export(() => {}, { "quantize": "int8", "optimizer": true }), /a checkpoint \(optimizer: true\) cannot be quantized/);
    await narrow.dispose();
});

test("a damaged file is refused with a clear message, before anything is allocated", async () => {
    const model = await makeModel();
    const bytes = await exportBytes(model);
    await model.dispose();
    const { header, data } = splitFile(bytes);
    const changed = (change) => {
        const copy = structuredClone(header);
        change(copy);
        return joinFile(copy, data);
    };
    const before = gw.memory();
    const cases = [
        [new Uint8Array(0), /ends in its first bytes; it is truncated/],
        [new TextEncoder().encode("PK\u0003\u0004 not a model at all"), /model\.import\(\) reads a GradWeaver model file, an ONNX file, a Keras file, an HDF5 file \(Keras's \.weights\.h5 or \.h5\) or TensorFlow\.js's model\.json, and this is a zip archive of none of them/],
        [bytes.slice(0, 40), /ends in its header; it is truncated/],
        [bytes.slice(0, bytes.length - 3), /ends in the values of variable "narrow\/weights"; it is truncated/],
        [joinFile(header, new Uint8Array([...data, 1, 2, 3])), /goes on after its last variable/],
        [changed((copy) => {
            copy.format = 6;
        }), /has format 6; this version of GradWeaver reads formats 1 to 5/],
        [changed((copy) => {
            copy.format = 5;
        }), /it is of format 5, but its decoding pass holds no inputs, which only it holds/],
        [changed((copy) => {
            copy.format = 2;
        }), /it is of format 2, but has no predictions, which only it holds/],
        [changed((copy) => {
            copy.format = 3;
        }), /it is of format 3, but has no phases, which only it holds/],
        [changed((copy) => {
            copy.model.phases = [{ "name": "one", "losses": [0], "variables": [] }];
        }), /it is of format 1, which holds no phases, but has some/],
        [changed((copy) => {
            copy.model.predictions = { "inference": [null], "master": null };
        }), /it is of format 1, which holds no predictions, but has some/],
        [changed((copy) => {
            copy.variables[0].byteLength += 4;
        }), /does not take the bytes its dtype and shape need/],
        [changed((copy) => {
            copy.variables[1].dtype = "float7";
        }), /has an unknown dtype, float7/],
        [changed((copy) => {
            copy.variables[0].role = "secret";
        }), /an unknown role/],
        [changed((copy) => {
            copy.graph.nodes.find((node) => node.op === "matmul").op = "evil";
        }), /Unknown op "evil"/],
        [changed((copy) => {
            copy.model.outputs.inference = [[9999, 0]];
        }), /Node 9999 does not exist/],
        [changed((copy) => {
            copy.model.losses = "everything";
        }), /The model file is damaged: the losses/],
        [changed((copy) => {
            copy.model.outputs = {};
        }), /does not say what the model's outputs are/],
        [changed((copy) => {
            copy.variables[0].name = "nobody";
        }), /it has values for variable "nobody"/],
        [changed((copy) => {
            copy.optimizer.type = "magic";
        }), /an optimizer of unknown type "magic"/]
    ];
    for (const [source, message] of cases) {
        await assert.rejects(gw.model.import(source), message);
    }
    const length = new Uint8Array(bytes.slice(0, 12));
    new DataView(length.buffer).setUint32(8, 2 ** 31, true);
    await assert.rejects(gw.model.import(length), /its header would be 2147483648 bytes long/);
    assert.deepEqual(gw.memory(), before);

    // A source that fails is given up: a file stream is closed.
    let closed = false;
    const source = (async function* chunks() {
        try {
            yield bytes.slice(0, 20);
            yield new Uint8Array([1, 2, 3]);
        } finally {
            closed = true;
        }
    })();
    await assert.rejects(gw.model.import(source), /The model file is damaged: its header is not JSON|ends in its header/);
    assert.equal(closed, true);
});

test("a model with custom layers, losses and an optimizer of its own loads without them", async () => {
    class Scale extends Layer {
        build([shape]) {
            this.factor = this.addVariable("factor", [shape.at(-1)], { "initializer": new gw.initializers.HeNormal({ "seed": 1 }) });
        }

        call([x], ops, context) {
            if (context.training) {
                context.addLoss(ops.mul(0.01, ops.reduceSum(ops.mul(ops.read(this.factor), ops.read(this.factor)))));
            }
            return ops.mul(x, ops.read(this.factor));
        }
    }
    class Huber extends gw.losses.Loss {
        call(yTrue, yPred, ops) {
            const error = ops.abs(ops.sub(yTrue, yPred));
            return ops.reduceMean(ops.select(ops.greater(error, 1), ops.sub(error, 0.5), ops.mul(ops.mul(error, error), 0.5)), [1]);
        }
    }
    class Plain extends gw.optimizers.Adam {}
    const input = new Input({ "shape": [4] });
    const scaled = new Scale({ "name": "scale" }).connect(input);
    const output = new Dense({ "units": 2, "name": "out" }).connect(scaled);
    const options = { "inputs": [input], "outputs": [output], "losses": [new Huber()], "optimizer": new Plain() };
    const model = await gw.model.create(options);
    const dataset = makeDataset();
    await model.fit(dataset, { "epochs": 1 });
    const checkpoint = await exportBytes(model, { "optimizer": true });
    const expected = await predictValues(model, PROBE);
    // The layers go back to be used elsewhere; the loaded model does not need them.
    await model.dispose();
    const again = await gw.model.create(options);
    await again.dispose();

    // An optimizer class of the user's own is not saved: the loaded model is given one.
    assert.equal(splitFile(checkpoint).header.optimizer, null);
    const loaded = await gw.model.import(checkpoint, { "optimizer": new Plain() });
    assert.deepEqual(await predictValues(loaded, PROBE), expected);
    // Its loss, the extra loss term of the layer, and the Adam state came back with it.
    const resumed = await loaded.fit(dataset, { "epochs": 1 });
    assert.ok(Number.isFinite(resumed[0].losses.train[0]));
    await loaded.dispose();
});

test("dropout draws, and batch normalization's running averages, resume exactly from a checkpoint", async () => {
    const dataset = makeDataset();
    const build = () => {
        const input = new Input({ "shape": [4] });
        const hidden = new Dense({ "units": 8, "activation": "relu" }).connect(input);
        const normal = new gw.layers.BatchNormalization({ "momentum": 0.9 }).connect(hidden);
        const dropped = new gw.layers.Dropout({ "rate": 0.4, "seed": 5 }).connect(normal);
        const output = new Dense({ "units": 2 }).connect(dropped);
        return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }) });
    };
    const whole = await build();
    let checkpoint = null;
    let weights = null;
    const history = await whole.fit(dataset, {
        "epochs": 4,
        "callbacks": {
            "onEpochEnd": async (epoch) => {
                if (epoch === 1) {
                    checkpoint = await exportBytes(whole, { "optimizer": true });
                    weights = await exportBytes(whole);
                }
            }
        }
    });
    // The running averages are weights: a file without the optimizer has them too.
    const names = splitFile(weights).header.variables.map((entry) => entry.name);
    assert.ok(names.some((name) => name.endsWith("/movingMean")) && names.some((name) => name.endsWith("/movingVariance")));

    // The same steps draw the same values to drop, so training continues exactly.
    const resumed = await gw.model.import(checkpoint);
    assert.deepEqual(await resumed.fit(dataset, { "epochs": 2 }), history.slice(2));
    assert.deepEqual(await predictValues(resumed, PROBE), await predictValues(whole, PROBE));

    // The draws follow the seed, the position of the layer and the step, not how many layers
    // the program created before: the same model built again trains the same.
    const fresh = await build();
    assert.deepEqual(await fresh.fit(dataset, { "epochs": 4 }), history);
    // Predictions use the running averages, which the file of weights holds.
    const loaded = await gw.model.import(weights);
    const atCheckpoint = await gw.model.import(checkpoint);
    assert.deepEqual(await predictValues(loaded, PROBE), await predictValues(atCheckpoint, PROBE));
    await Promise.all([whole, resumed, fresh, loaded, atCheckpoint].map((model) => model.dispose()));
});
