// Regularizers (src/regularizers/): the terms of L1, L2 and L1L2 and their gradients, against the
// formulas; every layer option that takes one; once per variable, also where a layer is shared or
// held by another, and none where it is frozen; regularizers of one's own; saving, several
// resources, sections and narrow weights; and what is refused.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { INTERNALS } from "../../../src/model/model.js";
import { assertClose, assertSameValues, CPU } from "../../helpers/helpers.js";
import { arrayDataset, exportBytes, waveSamples } from "../../helpers/models.js";
import { regularizedModel, trainRegularized } from "../../helpers/regularized-models.js";
import { freeAll, numbersOf } from "../../helpers/weight-models.js";

const { "layers": L, "regularizers": R } = gw;
const RATE = 0.5;

async function weightsOf(model, weights = "declared") {
    const tensors = await model.getWeights({ weights });
    const numbers = await numbersOf(tensors);
    freeAll(tensors);
    return numbers;
}

// A dataset of `count` samples of ones for a model (its input and output shapes, without the batch).
function onesFor(model, count = 4) {
    const { layers } = model.summary();
    const tensor = ([, ...shape]) => new gw.data.Tensor(new Float32Array(shape.reduce((size, each) => size * each, 1)).fill(1), shape);
    const dataset = new gw.data.Dataset(async () => ({ "x": tensor(layers[0].outputShapes[0]), "y": tensor(layers.at(-1).outputShapes[0]) }), { "batch": count });
    dataset.add(...new Array(count).keys());
    return dataset;
}

// What one step of SGD does to the weights of a model whose loss weighs 0, so that only its
// regularizers move them: { before, after }.
async function stepOf(inputs, outputs, options = {}) {
    const model = await gw.model.create({ inputs, outputs, "losses": [new gw.losses.MeanSquaredError()], "lossWeights": [0], "optimizer": new gw.optimizers.SGD({ "learningRate": RATE }), ...options });
    // Biases start at 0, where a regularizer does nothing.
    const names = Object.keys(await weightsOf(model));
    const started = await model.getWeights({ names });
    const given = Object.fromEntries(await Promise.all(names.map(async (name) => [name, new gw.data.Tensor((await started[name].data()).map((value, index) => value + (index % 3 - 1.25) / 4), [...started[name].shape])])));
    await model.setWeights(given);
    [started, given].forEach(freeAll);
    const before = await weightsOf(model);
    await model.fit(onesFor(model), { "epochs": 1 });
    const after = await weightsOf(model);
    const terms = model[INTERNALS]().built.parts.extraLosses.length;
    await model.dispose();
    return { before, after, terms };
}

const pulled = (values, l1, l2) => values.map((value) => value - RATE * (l1 * Math.sign(value) + 2 * l2 * value));

test("L1, L2 and L1L2 pull the weights as their gradients say, with Keras's defaults", async () => {
    for (const [regularizer, l1, l2] of [
        [new R.L1(), 0.01, 0], [new R.L2(), 0, 0.01], [new R.L1L2(), 0, 0],
        [new R.L1({ "l1": 0.2 }), 0.2, 0], [new R.L2({ "l2": 0.1 }), 0, 0.1], [new R.L1L2({ "l1": 0.05, "l2": 0.2 }), 0.05, 0.2]
    ]) {
        const input = new L.Input({ "shape": [3] });
        const { before, after } = await stepOf([input], [new L.Dense({ "name": "dense", "units": 2, "kernelRegularizer": regularizer }).connect(input)]);
        assertClose(after["dense/kernel"], pulled(before["dense/kernel"], l1, l2), 1e-6);
        assertSameValues(after["dense/bias"], before["dense/bias"], "the bias has none");
    }
});

// [the layer's class, its other options, the input's shape, option -> the weights it is of]
const KERNEL_AND_BIAS = { "kernelRegularizer": ["kernel"], "biasRegularizer": ["bias"] };
const HEADS = { "kernelRegularizer": ["query/kernel", "key/kernel", "value/kernel", "output/kernel"], "biasRegularizer": ["query/bias", "key/bias", "value/bias", "output/bias"] };
const RECURRENT = { ...KERNEL_AND_BIAS, "recurrentRegularizer": ["recurrentKernel"] };
const DEPTHWISE = { "depthwiseRegularizer": ["kernel"], "biasRegularizer": ["bias"] };
const SEPARABLE = { "depthwiseRegularizer": ["depthwiseKernel"], "pointwiseRegularizer": ["pointwiseKernel"], "biasRegularizer": ["bias"] };
const LAYERS = [
    ["Dense", { "units": 2 }, [3], KERNEL_AND_BIAS],
    ["Conv1D", { "filters": 2, "kernelSize": 2 }, [4, 2], KERNEL_AND_BIAS],
    ["Conv2D", { "filters": 2, "kernelSize": 2 }, [4, 4, 2], KERNEL_AND_BIAS],
    ["Conv3D", { "filters": 2, "kernelSize": 2 }, [3, 3, 3, 2], KERNEL_AND_BIAS],
    ["Conv1DTranspose", { "filters": 2, "kernelSize": 2 }, [4, 2], KERNEL_AND_BIAS],
    ["Conv2DTranspose", { "filters": 2, "kernelSize": 2 }, [3, 3, 2], KERNEL_AND_BIAS],
    ["Conv3DTranspose", { "filters": 2, "kernelSize": 2 }, [2, 2, 2, 2], KERNEL_AND_BIAS],
    ["DepthwiseConv1D", { "kernelSize": 2 }, [4, 2], DEPTHWISE],
    ["DepthwiseConv2D", { "kernelSize": 2 }, [4, 4, 2], DEPTHWISE],
    ["SeparableConv1D", { "filters": 3, "kernelSize": 2 }, [4, 2], SEPARABLE],
    ["SeparableConv2D", { "filters": 3, "kernelSize": 2 }, [4, 4, 2], SEPARABLE],
    ["PReLU", {}, [3], { "alphaRegularizer": ["alpha"] }],
    ["Embedding", { "inputDim": 4, "outputDim": 3 }, [2], { "embeddingsRegularizer": ["embeddings"] }],
    ["PositionEmbedding", {}, [2, 3], { "embeddingsRegularizer": ["positions"] }],
    ["MultiHeadAttention", { "heads": 2, "keyDim": 2 }, [3, 4], HEADS],
    ["GroupQueryAttention", { "headDim": 2, "queryHeads": 2, "keyValueHeads": 1 }, [3, 4], HEADS],
    ["SimpleRNN", { "units": 2 }, [3, 2], RECURRENT],
    ["LSTM", { "units": 2 }, [3, 2], RECURRENT],
    ["GRU", { "units": 2 }, [3, 2], RECURRENT],
    ["GRU", { "units": 2, "resetAfter": false }, [3, 2], RECURRENT]
];

test("every initializer option of a layer has a regularizer beside it, of the same weights", async () => {
    // The layers of the table are those that take an initializer.
    const optionsOf = (type) => (typeof type === "function" ? [...(Object.hasOwn(type, "options") ? type.options : []), ...optionsOf(Object.getPrototypeOf(type))] : []);
    for (const [name, type] of Object.entries(L)) {
        const initialized = optionsOf(type).filter((option) => option.endsWith("Initializer")).map((option) => option.replace("Initializer", "Regularizer"));
        const listed = Object.keys(LAYERS.find(([listedName]) => listedName === name)?.[3] ?? {});
        assert.deepEqual(optionsOf(type).filter((option) => option.endsWith("Regularizer")).sort(), initialized.sort(), name);
        assert.deepEqual(listed.sort(), initialized, `${name} in the table`);
    }
    for (const [name, options, shape, regularized] of LAYERS) {
        for (const [option, weights] of Object.entries(regularized)) {
            const input = new L.Input({ shape });
            const layer = new L[name]({ "name": "layer", ...options, [option]: new R.L2({ "l2": 0.1 }) }).connect(input);
            const { before, after, terms } = await stepOf([input], [layer]);
            assert.equal(terms, weights.length, `${name}: ${option}`);
            for (const [weight, values] of Object.entries(before)) {
                const expected = weights.includes(weight.slice("layer/".length)) ? pulled(values, 0, 0.1) : values;
                assertClose(after[weight], expected, 1e-6);
            }
        }
    }
});

test("a term counts once for a shared layer, reaches a layer inside another, and is none for a frozen one", async () => {
    const l2 = () => new R.L2({ "l2": 0.1 });
    const input = new L.Input({ "shape": [3] });
    const dense = new L.Dense({ "name": "dense", "units": 3, "kernelRegularizer": l2() }).connect(input);
    const shared = await stepOf([input], [dense.share().connect(dense.share().connect(dense))]);
    assert.equal(shared.terms, 1);
    assertClose(shared.after["dense/kernel"], pulled(shared.before["dense/kernel"], 0, 0.1), 1e-6);

    const frozenInput = new L.Input({ "shape": [3] });
    const frozen = await stepOf([frozenInput], [new L.Dense({ "name": "last", "units": 1, "kernelRegularizer": l2() }).connect(new L.Dense({ "name": "frozen", "units": 3, "trainable": false, "kernelRegularizer": l2() }).connect(frozenInput))]);
    assert.equal(frozen.terms, 1);
    assertSameValues(frozen.after["frozen/kernel"], frozen.before["frozen/kernel"], "frozen");

    const steps = new L.Input({ "shape": [3, 2] });
    const both = new L.Bidirectional({ "name": "both", "layer": new L.GRU({ "name": "gru", "units": 2, "returnSequences": true, "recurrentRegularizer": l2() }) }).connect(steps);
    const each = new L.TimeDistributed({ "name": "each", "layer": new L.Dense({ "name": "inner", "units": 1, "kernelRegularizer": l2() }) }).connect(both);
    const { before, after, terms } = await stepOf([steps], [each]);
    assert.equal(terms, 3);
    for (const [name, values] of Object.entries(before)) {
        assertClose(after[name], /recurrentKernel|inner\/kernel/.test(name) ? pulled(values, 0, 0.1) : values, 1e-6);
    }
});

// A regularizer and a layer of one's own: the sum of the squares of what is above 1.
class Above extends R.Regularizer {
    constructor({ factor }) {
        super();
        this.factor = factor;
    }

    call(weight, ops) {
        const over = ops.relu(ops.sub(ops.abs(weight), 1));
        return ops.mul(ops.reduceSum(ops.mul(over, over)), this.factor);
    }
}

class Scale extends L.Layer {
    constructor(options) {
        super(options);
        this.regularizer = options.regularizer;
    }

    build([shape]) {
        this.factor = this.addVariable("factor", shape, { "initializer": new gw.initializers.Constant({ "value": 2 }), "regularizer": this.regularizer });
    }

    call([x], ops) {
        return ops.mul(x, ops.read(this.factor));
    }
}

test("a regularizer and a layer of one's own", async () => {
    const make = (regularizer) => {
        const input = new L.Input({ "shape": [3] });
        return [[input], [new Scale({ "name": "scale", regularizer }).connect(input)]];
    };
    const { before, after } = await stepOf(...make(new Above({ "factor": 0.1 })));
    assertClose(after["scale/factor"], before["scale/factor"].map((value) => value - RATE * 0.2 * Math.max(0, value - 1)), 1e-6);
    await assert.rejects(stepOf(...make(new (class extends R.Regularizer {
        call(weight) {
            return weight;
        }
    })())), /The regularizer of "scale\/factor" must return a scalar float value/);
    await assert.rejects(stepOf(...make(0.01)), /Layer "scale": "regularizer" of "factor" must be a regularizer/);
    await assert.rejects(stepOf(...make(new R.Regularizer())), /must implement call/);
});

const waves = () => arrayDataset(waveSamples(24), { "batch": 8 });

test("the terms are minimised but not reported, and the weights end smaller", async () => {
    const [model, plain] = [await regularizedModel(), await regularizedModel({ "regularized": false })];
    assert.deepEqual(await model.evaluate(waves()), await plain.evaluate(waves()), "the same losses from the same weights");
    const first = [(await model.fit(waves(), { "epochs": 1 }))[0].losses.train[0], (await plain.fit(waves(), { "epochs": 1 }))[0].losses.train[0]];
    assertClose([first[0]], [first[1]], 0.05);
    await Promise.all([model, plain].map((each) => each.fit(waves(), { "epochs": 40 })));
    const size = async (each) => (await weightsOf(each))["hidden/kernel"].reduce((sum, value) => sum + value * value, 0);
    assert.ok(await size(model) < 0.7 * await size(plain), "L2 keeps the kernel small");
    await Promise.all([model, plain].map((each) => each.dispose()));
});

test("a saved model keeps its terms: a checkpoint resumes bit for bit, also with new losses", async () => {
    const model = await regularizedModel();
    await model.fit(waves(), { "epochs": 2 });
    const bytes = await exportBytes(model, { "optimizer": true });
    const loaded = await gw.model.import(bytes);
    const replaced = await gw.model.import(bytes, { "losses": [new gw.losses.MeanSquaredError()] });
    const expected = await trainRegularized(model);
    assertSameValues(await trainRegularized(loaded), expected, "loaded");
    assertSameValues(await trainRegularized(replaced), expected, "with new losses");
    await Promise.all([model, loaded, replaced].map((each) => each.dispose()));
});

test("several resources train as one, and sections bit for bit", async () => {
    const ids = [await gw.backend.addResource({ "backend": CPU.name }), await gw.backend.addResource({ "backend": CPU.name })];
    const on = async (options) => {
        const model = await regularizedModel(options);
        const values = await trainRegularized(model);
        await model.dispose();
        return values;
    };
    const one = await on({ "resources": ids.slice(0, 1) });
    assertClose(await on({ "resources": ids }), one, 2e-5);
    assertClose(await on({ "resources": ids, "distribution": { "mode": "replicas", "shares": [1, 3] } }), one, 2e-5);
    assertSameValues(await on({ "resources": ids, "distribution": { "mode": "sections", "layers": { "hidden": ids[0], "scores": ids[1] } } }), one, "sections");
    await Promise.all(ids.map((id) => gw.backend.removeResource(id)));
});

test("the term of a narrow weight is of its rounded values, summed in its master's dtype", async () => {
    // 4096 values of 1: their sum is far above what fp8_e4m3 holds (448).
    const input = new L.Input({ "shape": [64] });
    const layer = new L.Dense({ "name": "dense", "units": 64, "useBias": false, "kernelInitializer": new gw.initializers.Ones(), "kernelRegularizer": new R.L2({ "l2": 0.1 }) }).connect(input);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [layer], "losses": [new gw.losses.MeanSquaredError()], "lossWeights": [0],
        "optimizer": new gw.optimizers.SGD({ "learningRate": RATE }), "compile": { "precision": "fp8_e4m3" }
    });
    const { built } = model[INTERNALS]();
    assert.equal(built.parts.extraLosses[0].dtype, "float32");
    await model.fit(onesFor(model), { "epochs": 2 });
    // 1 - 0.1 · 1 = 0.9, whose nearest fp8_e4m3 value is 0.875, and 0.9 - 0.1 · 0.875.
    assertClose((await weightsOf(model, "master"))["dense/kernel"], new Array(4096).fill(0.8125), 1e-6);
    await model.dispose();

    // The same with the dtype from a plan, and int8 codes: both train.
    const base = await regularizedModel();
    const planned = await gw.precision.apply(base, { "weights": { "hidden/kernel": "int8", "scores/kernel": "fp8_e5m2" }, "activations": {} });
    assert.equal(planned[INTERNALS]().built.parts.extraLosses.length, 3);
    assert.ok((await trainRegularized(planned)).every(Number.isFinite));
    await base.dispose();
    await planned.dispose();
});

test("what is no regularizer or no factor is refused", () => {
    assert.throws(() => new L.Dense({ "name": "dense", "units": 1, "kernelRegularizer": "l2" }), /Layer "dense": "kernelRegularizer" must be a regularizer, e\.g\. new gw\.regularizers\.L2/);
    assert.throws(() => new L.LSTM({ "units": 1, "recurrentRegularizer": 0.1 }), /"recurrentRegularizer" must be a regularizer/);
    assert.equal(new L.Dense({ "units": 1, "kernelRegularizer": null }).kernelRegularizer, null);
    assert.throws(() => new R.L2({ "l1": 0.1 }), /gw\.regularizers\.L2 has no option "l1"\. Its options: l2/);
    for (const value of [-1, NaN, Infinity, "0.1", null]) {
        assert.throws(() => new R.L1L2({ "l2": value }), /gw\.regularizers\.L1L2: "l2" must be a number from 0 up/);
    }
});
