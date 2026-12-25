// Edge cases of models: predictions, exports. Each a fixed bug.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { exportBytes } from "../../helpers/models.js";

const { Input, Dense, GRU, LayerNormalization, PReLU } = gw.layers;

// A fixed bug: predict() of one tensor resolves to the first output, and the other outputs of a
// model with several were never freed.
test("predict() of one tensor frees the outputs it does not return", async () => {
    const input = new Input({ "shape": [8] });
    const model = await gw.model.create({ "inputs": [input], "outputs": [new Dense({ "units": 2 }).connect(input), new Dense({ "units": 3 }).connect(input)] });
    const x = new gw.data.Tensor(new Float32Array(16), [2, 8]);
    (await model.predict(x)).dispose();
    const before = gw.memory().tensors;
    for (let round = 0; round < 3; round++) {
        (await model.predict(x)).dispose();
    }
    assert.equal(gw.memory().tensors, before);
    x.dispose();
    await model.dispose();
});

// A fixed bug: every trained weight of two dimensions was quantized, also a GRU's bias of two
// rows, a normalization's parameters over two axes and PReLU's slopes, whose last axis is no
// channel: they lost up to all of their value, and were not trained in the loaded model.
test("export({ quantize }) quantizes matrices and kernels only: weights of two dimensions that are added or multiplied stay", async () => {
    const input = new Input({ "shape": [5, 3] });
    const gru = new GRU({ "units": 4, "name": "gru", "returnSequences": true }).connect(input);
    const norm = new LayerNormalization({ "name": "norm", "axis": [1, 2] }).connect(gru);
    const slopes = new PReLU({ "name": "slopes" }).connect(norm);
    const model = await gw.model.create({ "inputs": [input], "outputs": [new Dense({ "units": 2, "name": "out" }).connect(slopes)] });
    const loaded = await gw.model.import(await exportBytes(model, { "quantize": "int8" }));
    const names = Object.keys(await loaded.getWeights()).sort();
    assert.deepEqual(names, [
        "gru/bias", "gru/kernel/codes", "gru/kernel/scale", "gru/recurrentKernel/codes", "gru/recurrentKernel/scale",
        "norm/beta", "norm/gamma", "out/bias", "out/kernel/codes", "out/kernel/scale", "slopes/alpha"
    ]);
    await loaded.dispose();
    await model.dispose();
});

// Fixed bugs of generation: a score of +Infinity (an overflowed logit) made every draw the least
// likely token, since its difference from itself is NaN, and a NaN score did the same.
test("sampling takes a token of infinite score, and refuses a NaN score", async () => {
    const { sampleToken, samplingOptions } = await import("../../../src/model/generation/sampling.js");
    const { Random } = await import("../../../src/core/random.js");
    const random = new Random(7, "sampling-edge-cases");
    for (const temperature of [0, 1]) {
        const options = samplingOptions({ temperature });
        for (let draw = 0; draw < 20; draw++) {
            assert.equal(sampleToken([0, Infinity, -5, -9], 0, 4, options, random), 1);
        }
        assert.throws(() => sampleToken([3, 1, NaN, -9], 0, 4, options, random), /score of token 2 is NaN/);
    }
    // No token is possible: any of them, not always the last.
    const drawn = new Set(Array.from({ "length": 60 }, () => sampleToken([-Infinity, -Infinity, -Infinity], 0, 3, samplingOptions({}), random)));
    assert.equal(drawn.size, 3);
});

// Fixed bugs: a decoder took a tensor of another step shape with as many values and read it as
// other sequences, took fractions as tokens, and gave a 16-bit model's outputs as float32.
test("a decoder's feed() checks the step's shape and the tokens, and gives outputs in the model's dtype", async () => {
    const features = new Input({ "shape": [6, 4] });
    const sequence = new gw.layers.LSTM({ "units": 5, "returnSequences": true }).connect(features);
    const model = await gw.model.create({ "inputs": [features], "outputs": [new Dense({ "units": 3 }).connect(sequence)], "generation": true, "compile": { "precision": "bfloat16" } });
    const decoder = model.decoder();
    const wrong = new gw.data.Tensor(new Float32Array(12), [2, 3, 2]);
    await assert.rejects(decoder.feed(wrong), /feed\(\) takes a tensor \[batch, steps, 4\], but got \[2, 3, 2\]/);
    const right = new gw.data.Tensor(new Float32Array(12), [1, 3, 4]);
    const output = await decoder.feed(right);
    assert.deepEqual([output.shape, output.dtype, decoder.position], [[1, 3], "bfloat16", 3]);
    [wrong, right, output].forEach((tensor) => tensor.dispose());
    await decoder.dispose();
    await model.dispose();

    const tokens = new Input({ "shape": [8], "dtype": "int32" });
    const embedded = new gw.layers.Embedding({ "inputDim": 11, "outputDim": 4 }).connect(tokens);
    const scores = new Dense({ "units": 11 }).connect(new gw.layers.LSTM({ "units": 4, "returnSequences": true }).connect(embedded));
    const writer = await gw.model.create({ "inputs": [tokens], "outputs": [scores], "generation": true });
    const steps = writer.decoder();
    await assert.rejects(steps.feed([1.5, 2.7]), /an array of tokens/);
    (await steps.feed([1, 2])).dispose();
    await steps.dispose();
    await writer.dispose();
});

// A fixed bug: the flags of a tokenizer.json's added tokens were dropped, so RoBERTa's "<mask>"
// (lstrip) kept the space before it as a token, and a token of whole words was cut out of longer
// ones. The expected ids are Hugging Face's rules for the flags.
test("a tokenizer.json's added tokens are found as their flags say: lstrip, rstrip, single_word", () => {
    const vocab = Object.fromEntries(["a", "b", "Ġ", "<mask>", "<sep>", "word", "s", "w", "o", "r", "d"].map((token, id) => [token, id]));
    const flags = { "lstrip": false, "rstrip": false, "single_word": false, "normalized": false, "special": true };
    const tokenizer = new gw.data.tokenizers.BytePair({ "tokenizer": {
        "model": { "type": "BPE", vocab, "merges": [] },
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false },
        "added_tokens": [
            { ...flags, "id": 3, "content": "<mask>", "lstrip": true },
            { ...flags, "id": 4, "content": "<sep>", "rstrip": true },
            { ...flags, "id": 5, "content": "word", "single_word": true, "special": false }
        ]
    } });
    const ids = (text) => Array.from(tokenizer.encode(text, { "parseSpecial": true }));
    assert.deepEqual(ids("a <mask> b"), [0, 3, 2, 1]);
    assert.deepEqual(ids("a <sep>  b"), [0, 2, 4, 1]);
    assert.deepEqual(ids("swords word"), [6, 7, 8, 9, 10, 6, 2, 5]);
    // An added token without a text is refused, not found between every two characters.
    assert.throws(() => new gw.data.tokenizers.BytePair({ "tokenizer": { "model": { "type": "BPE", vocab, "merges": [] }, "pre_tokenizer": { "type": "ByteLevel" }, "added_tokens": [{ ...flags, "id": 3, "content": "" }] } }), /added token 3 has no text/);
});

// Fixed gaps: a shuffle of "no" shuffled, and a warmup without its target was dropped silently.
test("a Dataset's shuffle and dropRemainder must be true or false; a cosine warmup needs its target", () => {
    assert.throws(() => new gw.data.Dataset(async (sample) => sample, { "shuffle": "no" }), /"shuffle" must be true or false/);
    assert.throws(() => new gw.data.Dataset(async (sample) => sample, { "dropRemainder": 1 }), /"dropRemainder" must be true or false/);
    assert.throws(() => new gw.optimizers.schedules.CosineDecay({ "initialLearningRate": 0.1, "decaySteps": 10, "warmupSteps": 5 }), /"warmupSteps" needs a "warmupTarget"/);
});

test("a plan that widens a 16-bit layer again brings its calculation back, from a plan and from compile.precision", async () => {
    const make = (options = {}) => {
        const input = new gw.layers.Input({ "name": "x", "shape": [8] });
        const hidden = new gw.layers.Dense({ "name": "hidden", "units": 16, "activation": "relu" }).connect(input);
        const out = new gw.layers.Dense({ "name": "out", "units": 2 }).connect(hidden);
        return gw.model.create({ "inputs": [input], "outputs": [out], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), ...options });
    };
    const predicted = async (model) => {
        const x = new gw.data.Tensor(Array.from({ "length": 24 }, (_, index) => Math.sin(index * 0.37) * 3), [3, 8]);
        const y = await model.predict(x);
        const values = Array.from(await y.data());
        [x, y].forEach((tensor) => tensor.dispose());
        return values;
    };
    const plain = await make();
    const expected = await predicted(plain);
    const narrowed = await gw.precision.apply(plain, { "activations": { "hidden": "float16" } });
    assert.notDeepEqual(await predicted(narrowed), expected);
    const widened = await gw.precision.apply(narrowed, { "activations": { "hidden": "float32" } });
    assert.deepEqual(await predicted(widened), expected);
    // The same weights (the seed's) in 16 bits by the compile option, then every tensor planned back.
    const compiled = await make({ "compile": { "precision": "float16" } });
    const { weights, activations } = gw.precision.planOf(compiled);
    const all = (names) => Object.fromEntries(Object.keys(names).map((name) => [name, "float32"]));
    const back = await gw.precision.apply(compiled, { "weights": all(weights), "activations": all(activations) });
    assert.deepEqual(await predicted(back), expected);
    // One 16-bit dtype for another: the operands are rounded once, to the new one.
    const other = await gw.precision.apply(narrowed, { "activations": { "hidden": "bfloat16" } });
    const direct = await gw.precision.apply(plain, { "activations": { "hidden": "bfloat16" } });
    assert.deepEqual(await predicted(other), await predicted(direct));
    for (const model of [plain, narrowed, widened, compiled, back, other, direct]) {
        await model.dispose();
    }
});

test("summary() of a model with phases counts as trainable only the weights a phase trains", async () => {
    class Difference extends gw.layers.Layer {
        call([a, b], ops) {
            return ops.reduceMean(ops.square(ops.sub(a, b)), [1]);
        }
    }
    const x = new gw.layers.Input({ "shape": [3] });
    const wanted = new gw.layers.Input({ "shape": [2] });
    const output = new gw.layers.Dense({ "units": 2, "name": "a" }).connect(new gw.layers.Dense({ "units": 4, "name": "untrained" }).connect(x));
    const model = await gw.model.create({
        "inputs": [x, wanted], "outputs": [output],
        "phases": [{ "name": "only", "objectives": [new Difference().connect(output, wanted)], "trains": (name) => name.startsWith("a/"), "optimizer": new gw.optimizers.SGD() }]
    });
    const summary = model.summary();
    assert.deepEqual([summary.parameters, summary.trainableParameters], [26, 10]);
    assert.deepEqual(summary.layers.flatMap((layer) => layer.weights.map((weight) => [weight.name, weight.trainable])), [["untrained/kernel", false], ["untrained/bias", false], ["a/kernel", true], ["a/bias", true]]);
    await model.dispose();
});
