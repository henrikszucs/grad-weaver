// The layers for sequences: MultiHeadAttention and its masks (causal, and a mask input such as a
// PaddingMask's), PositionEmbedding and Add, their values against a calculation by hand, what they
// refuse, and small Transformers that learn, save and load. (Dense on sequences and the batched
// matmul under attention are tested with the ops.)

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { hashString, philox, Random } from "../../../src/core/random.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { buildModel, RANDOM_STEP } from "../../../src/model/build/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { exportBytes } from "../../helpers/models.js";

const { Add, Dense, Embedding, Input, LayerNormalization, MultiHeadAttention, PaddingMask, PositionEmbedding } = gw.layers;

/**
 * One MultiHeadAttention named "attention" on inputs of `shapes` (without the batch dimension)
 * and `dtypes` (default float32). evaluate() runs its inference pass, or its training pass, on
 * samples given as flat arrays; weight() reads a variable of the layer by its short name
 * ("query/kernel").
 */
function attention(options, shapes, dtypes = []) {
    const dtypeOf = (index) => dtypes[index] ?? "float32";
    const inputs = shapes.map((shape, index) => new Input({ shape, "dtype": dtypeOf(index) }));
    const layer = new MultiHeadAttention({ "name": "attention", ...options }).connect(...inputs);
    const built = buildModel({ inputs, "outputs": [layer], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    const store = new VariableStore(built.graph);
    return {
        "weight": (name) => Array.from(store.get(`attention/${name}`).data),
        evaluate(samples, batch, { training = false, step = 0 } = {}) {
            const feeds = Object.fromEntries(built.inputNames.map((name, index) => [name, new Tensor(samples[index], [batch, ...shapes[index]], { "dtype": dtypeOf(index) })]));
            if (built.graph.inputs.has(RANDOM_STEP)) {
                feeds[RANDOM_STEP] = new Tensor([step], [], { "dtype": "uint32" });
            }
            const fetch = (training ? built.parts.outputs.training : built.parts.outputs.inference)[0];
            const [output] = run(built.graph, { feeds, "fetches": [fetch], "variables": store, "assign": [] });
            const result = { "shape": [...output.shape], "values": Array.from(output[VALUES]) };
            [output, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
            return result;
        },
        "release": () => built.release()
    };
}

// --- A calculation by hand, in doubles --------------------------------------------------------

// What the layer makes of a masked score (MASKED in src/ops/definitions/composite/attention.js).
// Less a real score, exp() of it is 0 in doubles too; and a step whose every score is masked
// weighs all positions alike, as in the layer.
const MASKED = -1e9;

const rowsOf = (values, rows, columns) => Array.from({ "length": rows }, (_, row) => values.slice(row * columns, (row + 1) * columns));
const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
// True where a value of a mask allows a look: 1 for a bool, a number other than 0 (or -0).
const looks = (value) => value > 0 || value < 0;

function project(rows, { kernel, bias }, units) {
    return rows.map((row) => Array.from({ "length": units }, (_, unit) => row.reduce((sum, value, index) => sum + value * kernel[index * units + unit], bias ? bias[unit] : 0)));
}

// `mask`: null, one value per position, or one row of them per step. `kept(head, step, position)`
// multiplies each weight: dropout's 0 or 1 / (1 - rate).
function byHand({ query, value, key, mask = null }, weights, { heads, keyDim, valueDim, units, causal = false }, kept = () => 1) {
    const queries = project(query, weights.query, heads * keyDim);
    const keys = project(key, weights.key, heads * keyDim);
    const values = project(value, weights.value, heads * valueDim);
    const allowed = (step, position) => (!causal || position <= step) && (mask === null || looks(Array.isArray(mask[0]) ? mask[step][position] : mask[position]));
    const joined = query.map(() => []);
    for (let head = 0; head < heads; head++) {
        const part = (row, size) => row.slice(head * size, (head + 1) * size);
        queries.forEach((row, step) => {
            const scores = keys.map((other, position) => (allowed(step, position) ? dot(part(row, keyDim), part(other, keyDim)) / Math.sqrt(keyDim) : MASKED));
            const largest = Math.max(...scores);
            const exps = scores.map((score) => Math.exp(score - largest));
            const total = exps.reduce((a, b) => a + b);
            for (let column = 0; column < valueDim; column++) {
                joined[step].push(exps.reduce((sum, weight, position) => sum + (weight / total) * kept(head, step, position) * part(values[position], valueDim)[column], 0));
            }
        });
    }
    return project(joined, weights.output, units);
}

/**
 * Dropout's factor of each weight of the layer named "attention" in training step `step`, as the
 * Dropout layer draws: number ((sample * heads + head) * steps + step) * positions + position of
 * its first random stream, "attention:random0", 0 where it is below the rate (as float32), and
 * 1 / (1 - rate) elsewhere.
 */
function droppedByHand({ heads, dropout, seed = 0 }, steps, positions, step) {
    return (sample) => (head, i, j) => {
        const index = ((sample * heads + head) * steps + i) * positions + j;
        const block = Math.floor(index / 4);
        const words = philox([block, 0, step, 0], [seed, hashString("attention:random0")]);
        return (words[3 - (index % 4)] >>> 8) * 2 ** -24 < Math.fround(dropout) ? 0 : 1 / (1 - dropout);
    };
}

/**
 * Runs a MultiHeadAttention of `options` on random sequences of `shapes`, and on `mask`
 * ({ shape, dtype, values }: a mask input for a batch of 2) if one is given, and compares its
 * results with byHand(); with `options.dropout`, its training pass in training step 3. Returns
 * them: { shape, values }.
 */
function compareByHand(random, options, shapes, mask = null) {
    const batch = 2;
    const model = mask
        ? attention({ ...options, "mask": true }, [...shapes, mask.shape], [...shapes.map(() => "float32"), mask.dtype])
        : attention(options, shapes);
    const samples = shapes.map(([length, features]) => Array.from({ "length": batch * length * features }, () => random.normal()));
    const units = options.outputDim ?? shapes[0][1];
    const step = 3;
    const result = model.evaluate(mask ? [...samples, mask.values] : samples, batch, { "training": Boolean(options.dropout), step });
    assert.deepEqual(result.shape, [batch, shapes[0][0], units]);
    const positions = (shapes[2] ?? shapes[1] ?? shapes[0])[0];
    const dropped = options.dropout ? droppedByHand(options, shapes[0][0], positions, step) : () => () => 1;
    const weights = Object.fromEntries(["query", "key", "value", "output"].map((name) => [name, {
        "kernel": model.weight(`${name}/kernel`),
        "bias": options.useBias === false ? null : model.weight(`${name}/bias`)
    }]));
    const expected = [];
    for (let sample = 0; sample < batch; sample++) {
        const [query, value = query, key = value] = shapes.map(([length, features], index) => rowsOf(samples[index].slice(sample * length * features, (sample + 1) * length * features), length, features));
        let sampleMask = null;
        if (mask) {
            const size = mask.shape.reduce((a, b) => a * b, 1);
            const values = mask.values.slice(sample * size, (sample + 1) * size);
            sampleMask = mask.shape.length === 1 ? values : rowsOf(values, ...mask.shape);
        }
        expected.push(...byHand({ query, value, key, "mask": sampleMask }, weights, { "valueDim": options.keyDim, ...options, units }, dropped(sample)).flat());
    }
    assertClose(result.values, expected, 1e-5);
    model.release();
    return result;
}

const biased = { "biasInitializer": new gw.initializers.RandomUniform({ "min": -0.5, "max": 0.5 }) };

test("MultiHeadAttention: self-attention, attention to other sequences, and the causal mask, as calculated by hand", () => {
    const random = new Random(5, "attention");
    const cases = [
        [{ "heads": 2, "keyDim": 3, ...biased }, [[4, 5]]],
        [{ "heads": 3, "keyDim": 2, "valueDim": 4, "outputDim": 6, ...biased }, [[4, 5], [6, 3]]],
        [{ "heads": 1, "keyDim": 4, "useBias": false }, [[3, 2], [5, 2], [5, 7]]],
        [{ "heads": 2, "keyDim": 3, "causal": true, ...biased }, [[4, 5]]],
        [{ "heads": 2, "keyDim": 2, "causal": true }, [[3, 4], [5, 4]]]
    ];
    for (const [options, shapes] of cases) {
        compareByHand(random, options, shapes);
    }
});

test("MultiHeadAttention with dropout, training: the weights it keeps, scaled, as calculated by hand", () => {
    const random = new Random(6, "attention");
    const cases = [
        [{ "heads": 2, "keyDim": 3, "dropout": 0.5, ...biased }, [[4, 5]]],
        [{ "heads": 3, "keyDim": 2, "valueDim": 4, "dropout": 0.3, "seed": 11, "causal": true, ...biased }, [[4, 5], [6, 3]]],
        // Heads of 40 numbers, which attentionDropout runs as its decomposition.
        [{ "heads": 1, "keyDim": 40, "dropout": 0.25, "seed": 2 }, [[3, 2], [5, 7]]]
    ];
    for (const [options, shapes] of cases) {
        const result = compareByHand(random, options, shapes);
        assert.ok(result.values.every(Number.isFinite));
    }
    // With a padding mask too.
    compareByHand(random, { "heads": 2, "keyDim": 2, "dropout": 0.5, "causal": true }, [[3, 4], [5, 4]], { "shape": [5], "dtype": "bool", "values": [1, 1, 0, 1, 0, 1, 0, 1, 1, 1] });
});

test("MultiHeadAttention with a mask per position or per step, of bools or numbers, with the causal mask or not, as calculated by hand", () => {
    const random = new Random(8, "masks");
    const bools = (count) => Array.from({ "length": count }, () => (random.below(4) === 0 ? 0 : 1));
    // Each case: the options, the sequences, and the mask of a batch of 2.
    const cases = [
        // Padding at the end of each sequence, as bools.
        [{ "heads": 2, "keyDim": 3, ...biased }, [[4, 5]], { "shape": [4], "dtype": "bool", "values": [1, 1, 1, 0, 1, 1, 0, 0] }],
        // With the causal mask, a step looks where both allow: step 0 of the first sample nowhere.
        [{ "heads": 2, "keyDim": 3, "causal": true, ...biased }, [[4, 5]], { "shape": [4], "dtype": "bool", "values": [0, 1, 1, 1, 1, 0, 1, 1] }],
        // Numbers: any but 0 and -0 allows a look, also the smallest float32 above 0.
        [{ "heads": 3, "keyDim": 2, "valueDim": 4, "outputDim": 6, ...biased }, [[4, 5], [6, 3]], { "shape": [6], "dtype": "float32", "values": [1, 0.5, -2, 0, -0, 3, 0, 1e-45, 1, 1, -1e30, 0] }],
        [{ "heads": 1, "keyDim": 4, "useBias": false, "causal": true }, [[3, 2], [5, 2], [5, 7]], { "shape": [5], "dtype": "uint8", "values": [0, 1, 2, 255, 1, 1, 0, 0, 1, 1] }],
        // A mask per step and position.
        [{ "heads": 2, "keyDim": 2, ...biased }, [[3, 4], [5, 4]], { "shape": [3, 5], "dtype": "bool", "values": bools(30) }],
        [{ "heads": 2, "keyDim": 3, "causal": true }, [[4, 5]], { "shape": [4, 4], "dtype": "float32", "values": bools(32).map((value) => value * random.normal()) }]
    ];
    for (const [options, shapes, mask] of cases) {
        compareByHand(random, options, shapes, mask);
    }
});

test("a masked MultiHeadAttention does not look at what its mask hides", () => {
    const random = new Random(9, "padding");
    const numbers = (count) => Array.from({ "length": count }, () => random.normal());
    // The values of a sequence of `features` with what `mask` hides changed.
    const changed = (values, mask, features) => values.map((value, index) => (mask[Math.floor(index / features)] ? value : value + 10));

    // Attention to another sequence, padded at its end: no result changes, exactly.
    const cross = attention({ "heads": 2, "keyDim": 3, "mask": true }, [[4, 3], [5, 3], [5]], ["float32", "float32", "bool"]);
    const [query, value] = [numbers(24), numbers(30)];
    const padding = [1, 1, 1, 0, 0, 1, 1, 1, 1, 0];
    const before = cross.evaluate([query, value, padding], 2);
    assert.deepEqual(cross.evaluate([query, changed(value, padding, 3), padding], 2).values, before.values);
    // The same in the training pass, and with numbers as the mask.
    const floats = attention({ "heads": 2, "keyDim": 3, "mask": true }, [[4, 3], [5, 3], [5]], ["float32", "float32", "float32"]);
    const numeric = padding.map((allowed) => allowed * 3.5);
    const trained = floats.evaluate([query, value, numeric], 2, { "training": true });
    assert.deepEqual(floats.evaluate([query, changed(value, padding, 3), numeric], 2, { "training": true }).values, trained.values);
    cross.release();
    floats.release();

    // Self-attention on a sequence padded in front, with the causal mask: the steps that are not
    // padding see none of it. The padding steps see nothing at all, so they weigh every
    // position alike, the padding too.
    const self = attention({ "heads": 2, "keyDim": 3, "causal": true, "mask": true }, [[5, 4], [5]], ["float32", "bool"]);
    const x = numbers(40);
    const front = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const first = self.evaluate([x, front], 2).values;
    const second = self.evaluate([changed(x, front, 4), front], 2).values;
    // [2, 5, 4]: the first 8 values are steps 0 and 1 of the first sample.
    assert.deepEqual(second.slice(8), first.slice(8));
    assert.notDeepEqual(second.slice(0, 8), first.slice(0, 8));
    self.release();
});

test("a step that may look at no position weighs every position alike, and stays finite", () => {
    const random = new Random(10, "nothing to see");
    // In the first sample step 1 sees nothing; in the second no step sees anything. The values
    // are large: a weight that is not exactly 0 at a hidden position would show.
    const hidden = { "shape": [3, 3], "dtype": "float32", "values": [1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
    const result = compareByHand(random, { "heads": 2, "keyDim": 3, ...biased }, [[3, 4], [3, 4]], hidden);
    assert.ok(result.values.every(Number.isFinite), `${result.values}`);
    const all = compareByHand(random, { "heads": 1, "keyDim": 2, "causal": true }, [[4, 2]], { "shape": [4], "dtype": "bool", "values": [0, 0, 0, 0, 0, 0, 0, 1] });
    assert.ok(all.values.every(Number.isFinite), `${all.values}`);
});

test("PaddingMask: true where a value is not the padding, false where it is, for any dtype", async () => {
    const maskOf = async (values, shape, dtype, options = {}) => {
        const input = new Input({ "shape": shape.slice(1), dtype });
        const model = await gw.model.create({ "inputs": [input], "outputs": [new PaddingMask(options).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
        const tensor = new gw.data.Tensor(values, shape, { dtype });
        const output = await model.predict(tensor);
        const result = { "dtype": output.dtype, "shape": [...output.shape], "values": Array.from(await output.data()) };
        [tensor, output].forEach((each) => each.dispose());
        await model.dispose();
        return result;
    };
    // Tokens padded with 0.
    assert.deepEqual(await maskOf([5, 2, 0, 0, 0, 7, 0, 1], [2, 4], "int32"), { "dtype": "bool", "shape": [2, 4], "values": [1, 1, 0, 0, 0, 1, 0, 1] });
    // Another padding, and other dtypes.
    assert.deepEqual((await maskOf([-1, 3, -1, 0, -2, -1], [2, 3], "int32", { "padding": -1 })).values, [0, 1, 0, 1, 1, 0]);
    assert.deepEqual((await maskOf([0, 1, 255, 254], [1, 4], "uint8", { "padding": 255 })).values, [1, 1, 0, 1]);
    assert.deepEqual((await maskOf([3, 0, -8, 7], [1, 4], "int4", { "padding": -8 })).values, [1, 1, 0, 1]);
    assert.deepEqual((await maskOf([1, 0, 0, 1], [2, 2], "bool")).values, [1, 0, 0, 1]);
    // Floats are compared exactly: -0 is 0, the smallest number above 0 is not, and NaN, which
    // is neither larger nor smaller, counts as padding.
    assert.deepEqual(await maskOf([0, -0, 1e-45, -1e-45, 2.5, NaN, Infinity, -Infinity], [2, 2, 2], "float32"), { "dtype": "bool", "shape": [2, 2, 2], "values": [0, 0, 1, 1, 1, 0, 1, 1] });
    assert.deepEqual((await maskOf([0.5, 1.5, 0.25], [1, 3], "float64", { "padding": 0.5 })).values, [0, 1, 1]);
    // A padding that the dtype does not hold is no value of it.
    assert.deepEqual((await maskOf([0, 1, 2], [1, 3], "int32", { "padding": 0.5 })).values, [1, 1, 1]);
});

test("MultiHeadAttention, its mask, PaddingMask, PositionEmbedding and Add refuse what they cannot use", async () => {
    assert.throws(() => new MultiHeadAttention({ "heads": 0, "keyDim": 2 }), /"heads" must be a positive integer/);
    assert.throws(() => new MultiHeadAttention({ "heads": 2 }), /"keyDim" must be a positive integer/);
    assert.throws(() => new MultiHeadAttention({ "heads": 2, "keyDim": 2, "outputDim": 1.5 }), /"outputDim" must be a positive integer/);
    assert.throws(() => new MultiHeadAttention({ "heads": 2, "keyDim": 2, "dropout": 1 }), /"dropout" must be a number from 0 up to/);
    assert.throws(() => new MultiHeadAttention({ "heads": 2, "keyDim": 2, "kernelInitializer": {} }), /"kernelInitializer" must be an initializer/);
    assert.throws(() => new PositionEmbedding({ "embeddingsInitializer": 3 }), /"embeddingsInitializer" must be an initializer/);
    for (const padding of ["0", NaN, Infinity, null]) {
        assert.throws(() => new PaddingMask({ padding }), /"padding" must be a finite number/);
    }
    assert.match(new MultiHeadAttention({ "heads": 1, "keyDim": 1 }).name, /^multiHeadAttention_\d+$/);
    assert.match(new PositionEmbedding().name, /^positionEmbedding_\d+$/);
    assert.match(new Add().name, /^add_\d+$/);
    assert.match(new PaddingMask().name, /^paddingMask_\d+$/);

    const create = (inputs, output) => gw.model.create({ inputs, "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    const flat = new Input({ "shape": [5] });
    await assert.rejects(create([flat], new MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "flat" }).connect(flat)), /"flat" takes sequences \[batch, steps, features\], but got an input of \[5\]/);
    const query = new Input({ "shape": [4, 5] });
    const value = new Input({ "shape": [6, 3] });
    const key = new Input({ "shape": [5, 3] });
    await assert.rejects(create([query, value, key], new MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "mismatch" }).connect(query, value, key)), /"mismatch": the key and the value need one number of positions, but have 5 and 6/);
    const many = [4, 4, 4, 4].map(() => new Input({ "shape": [2, 2] }));
    await assert.rejects(create(many, new MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "many" }).connect(...many)), /"many" takes one to three inputs/);
    const ints = new Input({ "shape": [3, 2], "dtype": "int32" });
    await assert.rejects(create([ints], new MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "ints" }).connect(ints)), /"ints" takes float sequences/);
    const vector = new Input({ "shape": [3] });
    await assert.rejects(create([vector], new PositionEmbedding({ "name": "vector" }).connect(vector)), /"vector" takes sequences/);
    const single = new Input({ "shape": [3] });
    await assert.rejects(create([single], new Add({ "name": "single" }).connect(single)), /"single" adds up two or more inputs/);

    // A mask must fit the query's steps and the key's positions.
    const masked = (name, ...sources) => new MultiHeadAttention({ "heads": 1, "keyDim": 2, "mask": true, name }).connect(...sources);
    const sequences = [new Input({ "shape": [4, 5] }), new Input({ "shape": [6, 3] })];
    const wrong = [[5], [6, 6], [4, 5], [4, 6, 1], []].map((shape) => new Input({ shape, "dtype": "bool" }));
    for (const mask of wrong) {
        await assert.rejects(create([...sequences, mask], masked(`shape${mask.name}`, ...sequences, mask)), /its mask must be \[6\] \(one value per position\) or \[4, 6\] \(per step and position\) besides the batch dimension, but it is \[/);
    }
    // One to three sequences, then the mask.
    const padding = new Input({ "shape": [2], "dtype": "bool" });
    await assert.rejects(create([...many, padding], masked("tooMany", ...many, padding)), /"tooMany" takes one to three inputs \(query, value, key\) and then its mask, but 5 are connected/);
    const alone = new Input({ "shape": [2], "dtype": "bool" });
    await assert.rejects(create([alone], masked("alone", alone)), /"alone" takes one to three inputs \(query, value, key\) and then its mask, but 1 is connected/);
    // A mask that is a float sequence is not taken for the value: [4, 5] is no mask of [4, 5].
    const twin = new Input({ "shape": [4, 5] });
    const other = new Input({ "shape": [4, 5] });
    await assert.rejects(create([twin, other], masked("twin", twin, other)), /"twin": its mask must be \[4\]/);
    // A shared node checks its own mask, since its sequences may be of other lengths: a mask of
    // positions by steps, which a reshape would take without a word, is refused.
    const first = [new Input({ "shape": [4, 5] }), new Input({ "shape": [4], "dtype": "bool" })];
    const original = masked("original", ...first);
    const second = [new Input({ "shape": [2, 5] }), new Input({ "shape": [3, 5] }), new Input({ "shape": [3, 2], "dtype": "bool" })];
    const shared = original.share({ "name": "shared" }).connect(...second);
    await assert.rejects(gw.model.create({ "inputs": [...first, ...second], "outputs": [original, shared], "losses": [new gw.losses.MeanSquaredError(), new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() }), /"shared": its mask must be \[3\] \(one value per position\) or \[2, 3\] \(per step and position\) besides the batch dimension, but it is \[3, 2\]/);
    // PaddingMask takes one input.
    const [a, b] = [new Input({ "shape": [3] }), new Input({ "shape": [3] })];
    await assert.rejects(create([a, b], new PaddingMask({ "name": "pair" }).connect(a, b)), /"pair" takes 1 input\(s\), but 2 are connected/);
});

// Starting values 0, 1, 2, ...
class Counting extends gw.initializers.Initializer {
    initialize(shape) {
        return Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, (_, index) => index);
    }
}

test("PositionEmbedding adds row i of its table to step i, and Add sums its inputs", async () => {
    const steps = new Input({ "shape": [3, 2] });
    const positions = new PositionEmbedding({ "embeddingsInitializer": new Counting() }).connect(steps);
    const sum = new Add().connect(positions, steps, steps);
    const model = await gw.model.create({ "inputs": [steps], "outputs": [positions, sum], "losses": [new gw.losses.MeanSquaredError(), new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.1 }) });
    assert.deepEqual(positions.positions.shape, [3, 2]);
    const input = new gw.data.Tensor([10, 20, 30, 40, 50, 60, 1, 1, 1, 1, 1, 1], [2, 3, 2]);
    const [placed, summed] = await model.predict([input]);
    assert.deepEqual(Array.from(await placed.data()), [10, 21, 32, 43, 54, 65, 1, 2, 3, 4, 5, 6]);
    assert.deepEqual(Array.from(await summed.data()), [30, 61, 92, 123, 154, 185, 3, 4, 5, 6, 7, 8]);
    [placed, summed].forEach((tensor) => tensor.dispose());
    // The table trains: with zeros in and ones as targets, each row moves towards 1 - row.
    const dataset = new gw.data.Dataset(async () => ({ "x": new gw.data.Tensor(new Float32Array(6), [3, 2]), "y": [new gw.data.Tensor(new Float32Array(6).fill(1), [3, 2]), new gw.data.Tensor(new Float32Array(6), [3, 2])] }), { "batch": 2 });
    dataset.add(0, 1);
    await model.fit(dataset, { "epochs": 3 });
    const zeros = new gw.data.Tensor(new Float32Array(6), [1, 3, 2]);
    const [moved] = await model.predict([zeros]);
    const table = Array.from(await moved.data());
    assert.ok(table[0] > 0 && table[5] < 5, `the table moved towards 1: ${table}`);
    [input, zeros, moved].forEach((tensor) => tensor.dispose());
    await model.dispose();
});

// --- Small Transformers -----------------------------------------------------------------------

const VOCABULARY = 5;
const STEPS = 8;

// Token t is to be predicted from token t - 2, which only attention can see: each step's other
// layers see that step alone. The first two steps are always class 0.
function copyTask(count, seed) {
    const random = new Random(seed, "copy task");
    const dataset = new gw.data.Dataset(async (tokens) => {
        const target = new Float32Array(STEPS * VOCABULARY);
        tokens.forEach((_, step) => {
            target[step * VOCABULARY + (step < 2 ? 0 : tokens[step - 2])] = 1;
        });
        return { "x": new gw.data.Tensor(tokens, [STEPS], { "dtype": "int32" }), "y": new gw.data.Tensor(target, [STEPS, VOCABULARY]) };
    }, { "batch": 32, "shuffle": true, "seed": seed });
    for (let i = 0; i < count; i++) {
        dataset.add(Array.from({ "length": STEPS }, () => random.below(VOCABULARY)));
    }
    return dataset;
}

// The copy task on sequences of 0 to STEPS tokens from 1 to VOCABULARY - 1, padded with 0 in
// front, as a batch of prompts is for a model that writes: token t is to be predicted from token
// t - 2 where that is a token, and is class 0 elsewhere. With the causal mask, the padding steps
// may look at no position at all, and a sequence of padding alone has no step that may.
function paddedCopyTask(count, seed) {
    const random = new Random(seed, "padded copy task");
    const dataset = new gw.data.Dataset(async (tokens) => {
        const target = new Float32Array(STEPS * VOCABULARY);
        tokens.forEach((_, step) => {
            target[step * VOCABULARY + (step >= 2 && tokens[step - 2] !== 0 ? tokens[step - 2] : 0)] = 1;
        });
        return { "x": new gw.data.Tensor(tokens, [STEPS], { "dtype": "int32" }), "y": new gw.data.Tensor(target, [STEPS, VOCABULARY]) };
    }, { "batch": 32, "shuffle": true, "seed": seed });
    for (let i = 0; i < count; i++) {
        const padding = STEPS - random.below(STEPS + 1);
        dataset.add(Array.from({ "length": STEPS }, (_, step) => (step < padding ? 0 : 1 + random.below(VOCABULARY - 1))));
    }
    return dataset;
}

// Embedding and positions, a causal attention block with a residual connection and layer
// normalization, and a Dense layer on every step that gives the scores of the next token. With
// `mask`, the attention takes a PaddingMask of the tokens too.
async function transformer({ optimizer = new gw.optimizers.AdamW({ "learningRate": 0.01 }), mask = false } = {}) {
    const tokens = new Input({ "shape": [STEPS], "dtype": "int32" });
    const embedded = new PositionEmbedding().connect(new Embedding({ "inputDim": VOCABULARY, "outputDim": 16 }).connect(tokens));
    const sources = mask ? [embedded, new PaddingMask().connect(tokens)] : [embedded];
    const attended = new MultiHeadAttention({ "heads": 2, "keyDim": 8, "causal": true, mask }).connect(...sources);
    const block = new LayerNormalization().connect(new Add().connect(embedded, attended));
    const hidden = new Dense({ "units": 32, "activation": "relu" }).connect(block);
    const scores = new Dense({ "units": VOCABULARY }).connect(new Add().connect(block, new Dense({ "units": 16 }).connect(hidden)));
    return gw.model.create({
        "inputs": [tokens],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "metrics": [new gw.metrics.CategoricalAccuracy()],
        optimizer
    });
}

test("a small Transformer learns what only attention can see: the token two steps back", async () => {
    const model = await transformer();
    const history = await model.fit(copyTask(512, 1), { "epochs": 25 });
    const accuracy = history.at(-1).metrics.train[0];
    assert.ok(accuracy > 0.95, `accuracy ${accuracy} after training`);
    const test = await model.evaluate(copyTask(128, 2));
    assert.ok(test.metrics[0] > 0.95, `accuracy ${test.metrics[0]} on new sequences`);
    await model.dispose();
});

test("a small Transformer with a padding mask learns the token two steps back in padded sequences", async () => {
    const model = await transformer({ "mask": true });
    const history = await model.fit(paddedCopyTask(512, 4), { "epochs": 20 });
    // Every batch has steps that may look at nothing: their losses and gradients are finite.
    assert.ok(history.every((epoch) => Number.isFinite(epoch.losses.train[0])), "finite losses");
    const accuracy = history.at(-1).metrics.train[0];
    assert.ok(accuracy > 0.95, `accuracy ${accuracy} after training`);
    const test = await model.evaluate(paddedCopyTask(128, 5));
    assert.ok(test.metrics[0] > 0.95, `accuracy ${test.metrics[0]} on new sequences`);
    await model.dispose();
});

test("a model with attention saves and loads, and predicts the same, also with a padding mask", async () => {
    for (const mask of [false, true]) {
        const model = await transformer({ mask });
        await model.fit((mask ? paddedCopyTask : copyTask)(64, 3), { "epochs": 1 });
        const loaded = await gw.model.import(await exportBytes(model));
        const probe = new gw.data.Tensor([0, 1, 2, 3, 4, 0, 1, 2, 0, 0, 0, 3, 2, 2, 1, 1], [2, STEPS], { "dtype": "int32" });
        const [before, after] = [await model.predict(probe), await loaded.predict(probe)];
        assert.deepEqual(Array.from(await after.data()), Array.from(await before.data()));
        [probe, before, after].forEach((tensor) => tensor.dispose());
        await Promise.all([model.dispose(), loaded.dispose()]);
    }
});
