// Generation (`generation: true`, src/model/build/decoding.js and src/model/generation/): the
// decoding pass gives predict()'s scores at every position, token by token and with a prompt at
// once; a full context starts again from its last half; generate() and its sampling; saving,
// precision and replicas; custom layers; and what is refused.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { INTERNALS } from "../../../src/model/model.js";
import { sampleToken, samplingOptions } from "../../../src/model/generation/sampling.js";
import { decodingAgrees, generationModel, STEPS, VOCABULARY } from "../../helpers/generation-models.js";
import { exportBytes } from "../../helpers/models.js";

const { layers: L } = gw;
const builtOf = (model) => model[INTERNALS]().built;
const tokensTensor = (tokens) => new gw.data.Tensor(tokens.flat(), [tokens.length, tokens[0].length], { "dtype": "int32" });

// The best token after `tokens` (fewer than STEPS) by predict(), the rest of the context zeros.
async function bestAfter(model, tokens) {
    const padded = [...tokens, ...new Array(STEPS - tokens.length).fill(0)];
    const input = tokensTensor([padded]);
    const scores = await model.predict(input);
    const values = Array.from((await scores.data()).subarray((tokens.length - 1) * VOCABULARY, tokens.length * VOCABULARY));
    [input, scores].forEach((tensor) => tensor.dispose());
    return values.indexOf(Math.max(...values));
}

for (const kind of ["attention", "grouped", "recurrent", "mixed"]) {
    test(`the decoding pass of ${kind} layers gives predict()'s scores at every position`, async () => {
        const { tensors } = gw.memory();
        const model = await generationModel(kind);
        await decodingAgrees(model);
        assert.deepEqual(await model.generate([3, 1, 4], { "length": 12, "seed": 1 }).then((written) => written.length), 12);
        await model.dispose();
        assert.equal(gw.memory().tensors, tensors, "tensors left behind");
    });
}

test("a prompt runs as one inference pass where every state can start from it, and positions make a context", async () => {
    const expected = { "attention": [true, STEPS], "grouped": [true, STEPS], "recurrent": [false, null], "mixed": [false, STEPS] };
    for (const [kind, [prefill, window]] of Object.entries(expected)) {
        const model = await generationModel(kind);
        const built = builtOf(model);
        assert.equal(built.prefill !== null, prefill, kind);
        assert.equal(built.decoding.window, window, kind);
        await model.dispose();
    }
});

test("a full context starts again from its last half; without positions, decoding goes on", async () => {
    const model = await generationModel("attention");
    const decoder = model.decoder();
    const tokens = [3, 1, 4, 1, 5, 9, 2, 6, 5];
    (await decoder.feed(tokens.slice(0, STEPS))).dispose();
    assert.equal(decoder.position, STEPS);
    const scores = await decoder.feed([tokens[STEPS]]);
    // The last half, 4 tokens, and the new one.
    assert.equal(decoder.position, 5);
    const padded = [...tokens.slice(4), 0, 0, 0];
    const input = tokensTensor([padded]);
    const predicted = await model.predict(input);
    const expected = (await predicted.data()).subarray(4 * VOCABULARY, 5 * VOCABULARY);
    const actual = await scores.data();
    expected.forEach((value, index) => assert.ok(Math.abs(actual[index] - value) <= 1e-5, `${actual[index]} is not ${value}`));
    [scores, predicted, input].forEach((tensor) => tensor.dispose());
    await decoder.dispose();
    await model.dispose();

    const recurrent = await generationModel("recurrent");
    const steps = recurrent.decoder();
    (await steps.feed([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2])).dispose();
    assert.equal(steps.position, 12);
    await steps.dispose();
    await recurrent.dispose();
});

test("generate() takes the best token with temperature 0, stops at a stop token, and writes for several prompts", async () => {
    const model = await generationModel("attention");
    const prompt = [3, 1, 4];
    const greedy = [];
    for (let step = 0; step < 4; step++) {
        greedy.push(await bestAfter(model, [...prompt, ...greedy]));
    }
    const written = [];
    assert.deepEqual(await model.generate(prompt, { "length": 4, "temperature": 0, "onToken": (token, index) => written.push([token, index]) }), greedy);
    assert.deepEqual(written, greedy.map((token, index) => [token, index]));
    const stop = greedy.find((token, index) => index > 0 && !greedy.slice(0, index).includes(token));
    if (stop !== undefined) {
        assert.deepEqual(await model.generate(prompt, { "length": 4, "temperature": 0, stop }), greedy.slice(0, greedy.indexOf(stop)));
    }
    const other = [2, 7, 1];
    const both = await model.generate([prompt, other], { "length": 4, "temperature": 0 });
    assert.deepEqual(both, [greedy, await model.generate(other, { "length": 4, "temperature": 0 })]);
    // Beyond the context, and drawn from a seed: the same again.
    const long = await model.generate(prompt, { "length": 20, "seed": 5, "topK": 5, "topP": 0.9 });
    assert.equal(long.length, 20);
    assert.ok(long.every((token) => Number.isInteger(token) && token >= 0 && token < VOCABULARY));
    assert.deepEqual(await model.generate(prompt, { "length": 20, "seed": 5, "topK": 5, "topP": 0.9 }), long);
    await model.dispose();
});

test("sampling draws by the softmax of the scores over the temperature, among topK and topP", () => {
    const probabilities = [0.5, 0.3, 0.15, 0.05];
    const logits = probabilities.map(Math.log);
    const counts = (options, draws = 4000) => {
        const random = new Random(1, "test");
        const checked = samplingOptions(options);
        const found = new Array(4).fill(0);
        for (let draw = 0; draw < draws; draw++) {
            found[sampleToken(options.scores === "probabilities" ? probabilities : logits, 0, 4, checked, random)]++;
        }
        return found.map((count) => count / draws);
    };
    counts({}).forEach((share, token) => assert.ok(Math.abs(share - probabilities[token]) < 0.03, `${token}: ${share}`));
    assert.deepEqual(counts({ "scores": "probabilities" }), counts({}));
    assert.deepEqual(counts({ "temperature": 0 }), [1, 0, 0, 0]);
    assert.deepEqual(counts({ "topK": 1 }), [1, 0, 0, 0]);
    assert.deepEqual(counts({ "topP": 0.5 }), [1, 0, 0, 0]);
    const two = counts({ "topP": 0.75 });
    assert.ok(two[2] === 0 && two[3] === 0 && Math.abs(two[0] - 0.625) < 0.03, String(two));
    // A low temperature favours the best token, a high one evens them out.
    assert.ok(counts({ "temperature": 0.3 })[0] > 0.8);
    assert.ok(counts({ "temperature": 5 })[3] > 0.15);
});

test("a saved model generates as it did; precision and replicas keep generation", async () => {
    const model = await generationModel("grouped");
    const options = { "length": 12, "seed": 2, "temperature": 0.7 };
    const expected = await model.generate([3, 1, 4], options);
    const loaded = await gw.model.import(await exportBytes(model));
    assert.deepEqual(await loaded.generate([3, 1, 4], options), expected);
    await decodingAgrees(loaded);
    const checkpoint = await gw.model.import(await exportBytes(model, { "optimizer": true }));
    assert.deepEqual(await checkpoint.generate([3, 1, 4], options), expected);
    const planned = await gw.precision.apply(model, { "weights": { "attention1/query/kernel": "bfloat16" }, "activations": { "attention2": "float16" } });
    await decodingAgrees(planned, 1e-2);
    const half = await generationModel("attention", { "compile": { "precision": "float16" } });
    await decodingAgrees(half, 1e-2);
    const resources = await Promise.all([1, 2].map(() => gw.backend.addResource({ "backend": "js" })));
    const replicated = await generationModel("mixed", { resources });
    await decodingAgrees(replicated);
    for (const each of [model, loaded, checkpoint, planned, half, replicated]) {
        await each.dispose();
    }
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
});

test("a layer of one's own decodes with states, or as its call() where it is stepwise", async () => {
    // Each step plus the one before it.
    class WithPrevious extends gw.layers.Layer {
        call([x], ops) {
            const [batch, steps, features] = x.shape;
            const before = ops.concat([ops.broadcastTo(ops.constant(0, [], x.dtype), [batch, 1, features]), ops.slice(x, 1, 0, steps - 1)], 1);
            return ops.add(x, before);
        }

        decode([x], ops, context) {
            const [batch, , features] = x.shape;
            const last = context.state("last", [features], x.dtype);
            context.setState("last", ops.reshape(x, [batch, features]));
            return ops.add(x, ops.reshape(last, [batch, 1, features]));
        }
    }
    class Doubled extends gw.layers.Layer {
        static stepwise = true;

        call([x], ops) {
            return ops.mul(x, 2);
        }
    }
    const input = new L.Input({ "shape": [STEPS], "dtype": "int32" });
    const embedded = new L.Embedding({ "inputDim": VOCABULARY, "outputDim": 6 }).connect(input);
    const scores = new L.Dense({ "units": VOCABULARY }).connect(new Doubled({}).connect(new WithPrevious({}).connect(embedded)));
    const model = await gw.model.create({ "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam(), "generation": true });
    assert.equal(builtOf(model).decoding.window, null);
    await decodingAgrees(model);
    await model.dispose();
});

test("model.create() refuses generation with a layer that does not work one step at a time, by name", async () => {
    const create = (body, options = {}) => {
        const input = new L.Input({ "shape": [STEPS], "dtype": "int32" });
        const scores = new L.Dense({ "units": VOCABULARY }).connect(body(new L.Embedding({ "inputDim": VOCABULARY, "outputDim": 8 }).connect(input)));
        return gw.model.create({ "inputs": [input], "outputs": [scores], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "generation": true, ...options });
    };
    const refusals = [
        [(x) => new L.Reshape({ "name": "flat", "targetShape": [STEPS * 8] }).connect(x), /every layer must work one step at a time, but layer "flat" \(reshape\) does not/],
        [(x) => new L.MultiHeadAttention({ "name": "both", "heads": 2, "keyDim": 4 }).connect(x), /layer "both" \(multiHeadAttention\) is not a causal self-attention/],
        [(x) => new L.LSTM({ "name": "last", "units": 4 }).connect(x), /layer "last" \(lstm\) works one step at a time only with returnSequences/],
        [(x) => new L.GRU({ "name": "back", "units": 4, "returnSequences": true, "goBackwards": true }).connect(x), /layer "back" \(gru\)/],
        [(x) => new L.Softmax({ "name": "across", "axis": 1 }).connect(x), /layer "across" \(softmax\) works across the steps/],
        [(x) => new L.Conv1D({ "name": "conv", "filters": 4, "kernelSize": 3, "padding": "causal" }).connect(x), /layer "conv" \(conv1d\) does not/]
    ];
    for (const [body, message] of refusals) {
        await assert.rejects(create(body), message);
    }
    await assert.rejects(create((x) => x, { "generation": "yes" }), /"generation" must be true or false/);
    const resources = await Promise.all([1, 2].map(() => gw.backend.addResource({ "backend": "js" })));
    await assert.rejects(create((x) => x, { resources, "distribution": "sections" }), /a model in sections does not generate/);
    await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
    const [first, second] = [new L.Input({ "shape": [STEPS] }), new L.Input({ "shape": [STEPS] })];
    await assert.rejects(gw.model.create({ "inputs": [first, second], "outputs": [new L.Add({}).connect(first, second)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "generation": true }), /takes one input/);
    // The layers of a refused model are free again.
    const input = new L.Input({ "shape": [STEPS], "dtype": "int32" });
    const attended = new L.MultiHeadAttention({ "heads": 2, "keyDim": 4 }).connect(new L.Embedding({ "inputDim": VOCABULARY, "outputDim": 8 }).connect(input));
    const options = { "inputs": [input], "outputs": [attended], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };
    await assert.rejects(gw.model.create({ ...options, "generation": true }), /is not a causal self-attention/);
    const model = await gw.model.create(options);
    await model.dispose();
});

test("generate() and decoder() refuse a model without generation, and options that are not theirs", async () => {
    const input = new L.Input({ "shape": [STEPS], "dtype": "int32" });
    const scores = new L.Dense({ "units": VOCABULARY }).connect(new L.Embedding({ "inputDim": VOCABULARY, "outputDim": 4 }).connect(input));
    const plain = await gw.model.create({ "inputs": [input], "outputs": [scores], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    await assert.rejects(plain.generate([1], { "length": 2 }), /does not generate: create it with \{ generation: true \}/);
    assert.throws(() => plain.decoder(), /does not generate/);
    await plain.dispose();
    const model = await generationModel("attention");
    const refused = [
        [[1, 2], { "length": 0 }, /"length" must be/],
        [[1, 2], { "length": 2, "temperature": -1 }, /"temperature"/],
        [[1, 2], { "length": 2, "topP": 0 }, /"topP"/],
        [[1, 2], { "length": 2, "topK": 1.5 }, /"topK"/],
        [[1, 2], { "length": 2, "stop": "end" }, /"stop"/],
        [[1, 2], { "length": 2, "scores": "softmax" }, /"scores"/],
        [[1, 2], { "length": 2, "lenght": 3 }, /lenght/],
        [[], { "length": 2 }, /the prompt must be/],
        [[[1, 2], [3]], { "length": 2 }, /of one length/]
    ];
    for (const [prompt, options, message] of refused) {
        await assert.rejects(model.generate(prompt, options), message);
    }
    const decoder = model.decoder();
    (await decoder.feed([[1, 2], [3, 4]])).dispose();
    await assert.rejects(decoder.feed([5]), /was fed 2 sequence\(s\); reset\(\) it to feed 1/);
    await decoder.dispose();
    await assert.rejects(decoder.feed([5]), /has been disposed/);
    await model.dispose();
});

test("a file whose decoding pass is damaged is refused; one without it loads and does not generate", async () => {
    const model = await generationModel("attention");
    const bytes = await exportBytes(model);
    await model.dispose();
    const length = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + length)));
    const changed = (change) => {
        const copy = structuredClone(header);
        change(copy.model);
        const text = new TextEncoder().encode(JSON.stringify(copy));
        const file = new Uint8Array(12 + text.length + bytes.length - 12 - length);
        file.set(bytes.subarray(0, 8));
        new DataView(file.buffer).setUint32(8, text.length, true);
        file.set(text, 12);
        file.set(bytes.subarray(12 + length), 12 + text.length);
        return file;
    };
    const damaged = [
        (description) => {
            description.decoding.outputs = [];
        },
        (description) => {
            description.decoding.window = -1;
        },
        (description) => {
            description.decoding.prefill = [[0, 0]];
        },
        (description) => {
            description.decoding.states[0].output = "cache";
        }
    ];
    for (const change of damaged) {
        await assert.rejects(gw.model.import(changed(change)), /The model file is damaged: the decoding pass/);
    }
    await assert.rejects(gw.model.import(changed((description) => {
        description.decoding.input = "decode:nothing";
    })), /it has no graph input "decode:nothing"/);
    const without = await gw.model.import(changed((description) => {
        delete description.decoding;
    }));
    await assert.rejects(without.generate([1, 2], { "length": 2 }), /does not generate/);
    await without.dispose();
});
