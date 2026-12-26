// Generation of one of several inputs (`generation: { input }`, step 13 of the porting plan): a
// translator writes its target given its source, which is held. Its decoding pass agrees with
// predict() at every position, the encoder runs once per sequence and not in the pass, a saved
// translator writes after it is loaded (a file of format 5), a translator in sections writes bit for
// bit as on one resource, and what does not work one step at a time, or is given wrong, is refused
// by name.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { neededNodes } from "../../../src/core/runtime/step.js";
import { Layer } from "../../../src/layers/layer.js";
import { INTERNALS } from "../../../src/model/model.js";
import { exportBytes } from "../../helpers/models.js";
import { heldDecodingAgrees, SOURCES, STEPS, TARGETS, translatedScores, translatorModel, VOCABULARY } from "../../helpers/translator-models.js";

const L = gw.layers;
const headerOf = (bytes) => JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true))));

test("a translator writes its target given its source: the decoding pass agrees with predict() at every position", async () => {
    const { tensors } = gw.memory();
    const model = await translatorModel();
    await heldDecodingAgrees(model);
    // The source by its name works as the layer does.
    const named = await translatorModel({ "generation": { "input": "target" } });
    await heldDecodingAgrees(named);
    await Promise.all([model.dispose(), named.dispose()]);
    assert.equal(gw.memory().tensors, tensors);
});

test("the encoder runs once per sequence: in the step of the values held, not in the decoding pass", async () => {
    const model = await translatorModel();
    const { built } = model[INTERNALS]();
    const scopes = (fetches) => new Set([...neededNodes(fetches, [])].map((node) => node.scope));
    const encoder = ["source_embedding", "source_positions", "encoder", "encoded", "encoder_ff", "memory", "source_mask"];
    const decoding = scopes(built.decode.fetches);
    assert.deepEqual(encoder.filter((scope) => decoding.has(scope)), []);
    const held = scopes(built.held.fetches);
    assert.deepEqual(encoder.filter((scope) => !held.has(scope)), []);
    // What the pass holds: the source's mask and the keys and values of the two attentions to the
    // encoder's output, projected once; the mask of the target is a state beside the keys.
    assert.deepEqual(built.decoding.held.inputs, ["input:source"]);
    assert.deepEqual(built.decoding.held.values.map(({ input }) => input), ["decode:held:source_mask#0", "decode:held:cross/key", "decode:held:cross/value", "decode:held:turned_cross/key", "decode:held:turned_cross/value"]);
    assert.deepEqual(built.decoding.states.map(({ input }) => input), ["decode:state:self/key", "decode:state:self/value", "decode:state:self/mask"]);
    await model.dispose();
});

test("a saved translator writes after it is loaded; its file is format 5, which a reader of format 4 refuses", async () => {
    const model = await translatorModel();
    const bytes = await exportBytes(model);
    const header = headerOf(bytes);
    assert.equal(header.format, 5);
    assert.deepEqual(header.model.decoding.held.inputs, ["input:source"]);
    const loaded = await gw.model.import(bytes);
    assert.deepEqual(await translatedScores(loaded), await translatedScores(model));
    await heldDecodingAgrees(loaded);
    const options = { "length": 3, "temperature": 0, "inputs": [SOURCES, null] };
    assert.deepEqual(await loaded.generate(TARGETS.map((tokens) => tokens.slice(0, 1)), options), await model.generate(TARGETS.map((tokens) => tokens.slice(0, 1)), options));
    await Promise.all([model.dispose(), loaded.dispose()]);
    // A model that writes its one input is saved as before.
    const input = new L.Input({ "shape": [STEPS], "dtype": "int32" });
    const one = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": VOCABULARY }).connect(new L.Embedding({ "inputDim": VOCABULARY, "outputDim": 4 }).connect(input))], "generation": true });
    const plain = headerOf(await exportBytes(one));
    assert.equal(plain.format, 1);
    assert.equal(plain.model.decoding.held, undefined);
    await one.dispose();
});

test("a translator in sections writes bit for bit as on one resource, what it holds made once", async () => {
    const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "js" })];
    const whole = await translatorModel({ "resources": [ids[0]] });
    const weights = await whole.getWeights();
    const written = async (model) => {
        const decoder = model.decoder();
        const scores = [];
        for (let position = 0; position < STEPS; position++) {
            const result = await decoder.feed(TARGETS.map((tokens) => [tokens[position]]), position === 0 ? { "inputs": [SOURCES, null] } : undefined);
            scores.push(Array.from(await result.data()));
            result.dispose();
        }
        await decoder.reset();
        const prompt = await decoder.feed(TARGETS.map((tokens) => tokens.slice(0, 5)), { "inputs": [SOURCES, null] });
        scores.push(Array.from(await prompt.data()));
        prompt.dispose();
        await decoder.dispose();
        return scores;
    };
    const expected = await written(whole);
    await whole.dispose();
    // The encoder on the first section, the decoder on the second: the source's mask is read on
    // another section than it is made on, the keys and values of the attentions to the encoder on
    // the one that makes them.
    const encoder = ["source_mask", "source_embedding", "source_positions", "encoder", "encoded_sum", "encoded", "encoder_ff", "memory_sum", "memory"];
    const probe = await translatorModel({ "resources": [ids[0]], "distribution": "sections" });
    const layers = probe.distribution().resources[0].layers;
    await probe.dispose();
    const model = await translatorModel({ "resources": ids, "distribution": { "mode": "sections", "layers": Object.fromEntries(layers.map((name) => [name, ids[encoder.includes(name) ? 0 : 1]])) } });
    assert.equal(model.distribution().resources.length, 2);
    await model.setWeights(weights);
    assert.deepEqual(await written(model), expected);
    await heldDecodingAgrees(model);
    await model.dispose();
    Object.values(weights).forEach((tensor) => tensor.dispose());
    for (const id of ids) {
        await gw.backend.removeResource(id);
    }
});

// A layer whose decode() holds `holds` ("whole" by default), which its call() gives
// context.prefill() of its input.
class Holder extends Layer {
    static typeName = "holder";
    static options = ["holds"];
    constructor(options = {}) {
        super(options);
        this.holds = options.holds ?? "whole";
    }
    call([x], ops, context) {
        context.prefill?.("whole", x);
        return x;
    }
    decode([x], ops, context) {
        context.held(this.holds);
        return x;
    }
}

test("generation of one of several inputs refuses what does not work one step at a time, by name", async () => {
    const source = () => new L.Input({ "name": "source", "shape": [4], "dtype": "int32" });
    const target = () => new L.Input({ "name": "target", "shape": [STEPS], "dtype": "int32" });
    const embedded = (x) => new L.Embedding({ "inputDim": VOCABULARY, "outputDim": 8 }).connect(x);
    const create = (inputs, outputs, generation) => gw.model.create({ inputs, "outputs": [outputs].flat(), generation });
    const scores = (x) => new L.Dense({ "units": VOCABULARY }).connect(x);
    const [s, t] = [source(), target()];
    const cross = (options = {}) => scores(new L.MultiHeadAttention({ "name": "cross", "heads": 2, "keyDim": 4, ...options }).connect(embedded(t), embedded(s)));
    await assert.rejects(create([s, t], cross(), { "input": "nothing" }), /"generation": \{ input \} is the model input written, a layer of "inputs" or its name, but no input is named "nothing"/);
    await assert.rejects(create([s, t], cross(), { "input": target() }), /but it is not one of them/);
    await assert.rejects(create([s, t], cross(), { "input": t, "inputs": [] }), /The options of "generation": there is no option "inputs"/);
    await assert.rejects(create([s, t], cross(), "target"), /"generation" must be true or false, or \{ input \}/);
    await assert.rejects(create([s, t], cross(), true), /takes one input \(its sequences\), but it takes 2: name the one written with "generation": \{ "input": \.\.\. \}/);
    // Written the other way, the attention reads the steps of its keys: not one step at a time.
    await assert.rejects(create([s, t], cross(), { "input": s }), /layer "cross" \(multiHeadAttention\) is not a causal self-attention, nor an attention of the steps to sequences given once per sequence/);
    const [s2, t2] = [source(), target()];
    await assert.rejects(create([s2, t2], scores(new L.MultiHeadAttention({ "name": "causal", "heads": 2, "keyDim": 4, "causal": true }).connect(embedded(t2), embedded(s2))), { "input": t2 }),
        /layer "causal" \(multiHeadAttention\) is a causal attention to sequences given once per sequence/);
    const [s3, t3] = [source(), target()];
    await assert.rejects(create([s3, t3], [scores(embedded(t3)), scores(embedded(s3))], { "input": t3 }), /every output depends on the input written, "target", but output 1 \("dense_\d+"\) does not/);
    // A layer of one's own holds only what does not depend on the input written, and what its
    // call() gave.
    const t4 = target();
    await assert.rejects(create([t4], scores(new Holder({ "name": "holder" }).connect(embedded(t4))), { "input": t4 }), /Layer "holder" holds "whole" through the decoding pass, but it depends on the input written/);
    const t5 = target();
    await assert.rejects(create([t5], scores(new Holder({ "name": "asker", "holds": "missing" }).connect(embedded(t5))), { "input": "target" }), /Layer "asker" holds "missing" through the decoding pass, but its call\(\) gave context.prefill\(\) no value of that name/);
});

test("generate() and decoder() take the held inputs with the first steps, and refuse them otherwise", async () => {
    const { tensors } = gw.memory();
    const model = await translatorModel();
    const prompt = [1, 4];
    await assert.rejects(model.generate(prompt, { "length": 2 }), /generate\(\): this model writes "target" given "source": "inputs" needs one entry per model input \(2\), null in the place of "target"/);
    await assert.rejects(model.generate(prompt, { "length": 2, "inputs": [SOURCES[0]] }), /"inputs" needs one entry per model input \(2\)/);
    await assert.rejects(model.generate(prompt, { "length": 2, "inputs": [SOURCES[0], prompt] }), /"inputs" has a value in the place of "target" \(position 1\), which is written: give null there/);
    await assert.rejects(model.generate(prompt, { "length": 2, "inputs": [[1, 2, 3], null] }), /the held input "source" \(position 0\) must be a tensor \[1, 6\], or an array of 6 number\(s\)/);
    await assert.rejects(model.generate([prompt, prompt], { "length": 2, "inputs": [SOURCES[0], null] }), /must be a tensor \[2, 6\], or 2 arrays of 6 number\(s\), one per prompt/);
    const floats = new gw.data.Tensor(new Array(6).fill(1), [1, 6]);
    await assert.rejects(model.generate(prompt, { "length": 2, "inputs": [floats, null] }), /the held input "source" \(position 0\) must be of int32, but it is of float32/);
    const wide = new gw.data.Tensor(new Array(12).fill(1), [2, 6], { "dtype": "int32" });
    await assert.rejects(model.generate(prompt, { "length": 2, "inputs": [wide, null] }), /must be \[1, 6\] for 1 sequence\(s\), but it is \[2, 6\]/);
    // One prompt's source as an array of arrays works too.
    assert.equal((await model.generate(prompt, { "length": 2, "inputs": [[SOURCES[0]], null] })).length, 2);
    const decoder = model.decoder();
    await assert.rejects(decoder.feed([1]), /feed\(\): this model writes "target" given "source"/);
    (await decoder.feed([1], { "inputs": [SOURCES[0], null] })).dispose();
    await assert.rejects(decoder.feed([4], { "inputs": [SOURCES[0], null] }), /feed\(\): the held inputs come with the first steps; reset\(\) the decoder to give others/);
    await assert.rejects(decoder.feed([4], { "input": [SOURCES[0], null] }), /The options of feed\(\): there is no option "input"/);
    (await decoder.feed([4])).dispose();
    await decoder.reset();
    (await decoder.feed([1], { "inputs": [SOURCES[1], null] })).dispose();
    await decoder.dispose();
    [floats, wide].forEach((tensor) => tensor.dispose());
    await model.dispose();
    // A model that writes its one input takes no held inputs.
    const input = new L.Input({ "shape": [STEPS], "dtype": "int32" });
    const one = await gw.model.create({ "inputs": [input], "outputs": [new L.Dense({ "units": VOCABULARY }).connect(new L.Embedding({ "inputDim": VOCABULARY, "outputDim": 4 }).connect(input))], "generation": true });
    await assert.rejects(one.generate([1], { "length": 1, "inputs": [null] }), /generate\(\): "inputs" are the held inputs of a model that writes one of several, but this one writes its one input, "input_\d+"/);
    await one.dispose();
    assert.equal(gw.memory().tensors, tensors);
});
