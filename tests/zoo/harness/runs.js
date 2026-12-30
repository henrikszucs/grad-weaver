// A model of the zoo on one resource, as its test describes it, each time from the PyTorch side's
// starting weights: its predictions on a batch (and a language model's tokens written after a
// prompt); one training step of SGD, its loss and each weight's change (in float64), of the
// weights whose changes the PyTorch side writes (its spec's `changes`); and a short run's losses,
// step by step, with the model's own optimizer; in float16, the steps of each that loss scaling
// skipped. On the batches the PyTorch side takes, in the same order.

import gw from "../../../src/index.js";
import { INTERNALS } from "../../../src/model/model.js";
import { DYNAMIC } from "../../../src/optimizers/loss-scale.js";
import { pytorchKeyOf } from "./layout.js";

const DTYPES = new Map([[Float32Array, "float32"], [Float64Array, "float64"], [Int32Array, "int32"]]);

// An array, { values, shape }, or each of a list of them (the inputs of a model of several), made
// by `make`.
const each = (arrays, make) => (Array.isArray(arrays) ? arrays.map(make) : make(arrays));

// The data's float arrays in float64, for a model in float64: { predict, step, run } of { x, y }.
function inFloat64(data) {
    const wide = ({ values, shape }) => ({ "values": values instanceof Float32Array ? Float64Array.from(values) : values, shape });
    return Object.fromEntries(Object.entries(data).map(([part, arrays]) => [part, Object.fromEntries(Object.entries(arrays).map(([name, array]) => [name, each(array, wide)]))]));
}

// A tensor of an array, { values, shape }.
const tensorOf = ({ values, shape }) => new gw.data.Tensor(values, shape, { "dtype": DTYPES.get(values.constructor) });

// The tensor of an array's sample `index` (along its first axis).
function sampleOf({ values, shape }, index) {
    const size = values.length / shape[0];
    return new gw.data.Tensor(values.slice(index * size, (index + 1) * size), shape.slice(1), { "dtype": DTYPES.get(values.constructor) });
}

// The samples in arrays (one, or a list of them): the first's first axis.
const countOf = (arrays) => [arrays].flat()[0].shape[0];

// A dataset of the samples of `x` (one array, or one an input) and `y` (one, or one a loss), in
// their order, in batches.
function datasetOf({ x, y }, batch) {
    const sample = async (index) => ({ "x": each(x, (array) => sampleOf(array, index)), "y": each(y, (array) => sampleOf(array, index)) });
    const dataset = new gw.data.Dataset(sample, { batch });
    dataset.add(...Array.from({ "length": countOf(y) }, (_, index) => index));
    return dataset;
}

// How the starting weights go into a model: by PyTorch's layout, every weight found (strict), the
// ports' own layers by the layouts they declare (static pytorchLayout, models/own-layers.js), and
// the Dense layers that `conv1d` names by GPT-2's Conv1D.
const importAll = (model, initial, conv1d) => model.importWeights(initial, { "layout": "pytorch", "strict": true, conv1d });

// The learning rate of a run's optimizer: a number, or its `schedule` (CosineDecay's options).
const rateOf = ({ learningRate, schedule }) => (schedule ? new gw.optimizers.schedules.CosineDecay(schedule) : learningRate);

// The optimizers a run may take, from its settings, of form "pytorch": torch.optim's rules and its
// defaults for what the settings leave out, as python/zoo.py makes PyTorch's.
const OPTIMIZERS = {
    "sgd": (settings) => new gw.optimizers.SGD({ "learningRate": rateOf(settings), "momentum": settings.momentum ?? 0, "form": "pytorch" }),
    "adamw": ({ beta1 = 0.9, beta2 = 0.999, epsilon, weightDecay, ...rate }) => new gw.optimizers.AdamW({ "learningRate": rateOf(rate), beta1, beta2, epsilon, weightDecay, "form": "pytorch" })
};

// The weights whose changes are compared, by name, each the rows of it compared (undefined: all):
// those whose keys in PyTorch's state_dict the spec's `changes` chooses, { keys (a regular
// expression; all by default), rows ({ key: the first rows written }) }.
function chosenWeights(layers, types, { keys = "", rows = {} } = {}) {
    const chosen = new Map();
    const pattern = new RegExp(keys);
    for (const { name } of layers.flatMap(({ weights }) => weights)) {
        const { key } = pytorchKeyOf(name, types);
        if (pattern.test(key)) {
            chosen.set(name, rows[key]);
        }
    }
    return chosen;
}

// The `chosen` weights of the model by name, each { shape, values } in float64 (of a weight with
// rows chosen, those): the masters, where a weight has one (a 16-bit model's), which are what the
// optimizer changes, as PyTorch's autocast keeps its parameters in float32.
async function weightsOf(model, chosen) {
    const weights = await model.getWeights({ "weights": "master", "names": [...chosen.keys()] });
    const entries = [];
    for (const [name, tensor] of Object.entries(weights)) {
        const rows = chosen.get(name) ?? tensor.shape[0];
        const shape = [rows, ...tensor.shape.slice(1)];
        const values = await tensor.data();
        entries.push([name, { shape, "values": Float64Array.from(values.subarray(0, shape.reduce((product, length) => product * length, 1))) }]);
        tensor.dispose();
    }
    return new Map(entries);
}

// The scores that the decoding pass gives along `text` (token ids) after its first `prompt`, one
// step at a time: fed the prompt (with the held inputs `inputs` of a model that holds some), then
// each token after it but the last, a row of scores after each, one after another in float64.
async function decodedAlong(model, text, prompt, inputs) {
    const decoder = model.decoder();
    const rows = [];
    try {
        for (let at = prompt; at < text.length; at++) {
            const scores = await decoder.feed(at === prompt ? text.slice(0, prompt) : [text[at - 1]], at === prompt && inputs ? { inputs } : {});
            rows.push(await scores.data());
            scores.dispose();
        }
    } finally {
        await decoder.dispose();
    }
    const values = new Float64Array(rows.reduce((size, row) => size + row.length, 0));
    rows.reduce((offset, row) => (values.set(row, offset), offset + row.length), 0);
    return values;
}

// Each of `candidates`' sums of log-probabilities after `prompt`, token by token: the decoding
// pass's scores along the prompt and the candidate (decodedAlong()), as a beam search adds them.
async function sumsAlong(model, prompt, candidates, inputs) {
    const sums = [];
    for (const candidate of candidates) {
        const scores = await decodedAlong(model, [...prompt, ...candidate], prompt.length, inputs);
        const size = scores.length / candidate.length;
        let total = 0;
        sums.push(candidate.map((token, step) => {
            const row = scores.subarray(step * size, (step + 1) * size);
            const largest = row.reduce((most, score) => Math.max(most, score), -Infinity);
            total += row[token] - largest - Math.log(row.reduce((sum, score) => sum + Math.exp(score - largest), 0));
            return total;
        }));
    }
    return sums;
}

// The gradient, in inference mode, of the sum of each image's score of class `sample % classes` with
// respect to `images` (an array): through ops.predict() in a Computation
// (docs/plans/done/2026-12-30-models-in-computations.md), in float64.
async function gradientOf(model, images, classes) {
    const x = tensorOf(images);
    const [batch] = images.shape;
    const picks = new gw.data.Tensor(Array.from({ "length": batch * classes }, (_, index) => (index % classes === Math.floor(index / classes) % classes ? 1 : 0)), [batch, classes], { "dtype": x.dtype });
    const computation = new gw.ops.Computation({
        "models": [model],
        "call": (ops, given, chosen) => ops.gradients(ops.reduceSum(ops.mul(ops.cast(ops.predict(model, given), chosen.dtype), chosen)), [given])[0]
    });
    try {
        const gradient = await computation.run([x, picks]);
        const values = Float64Array.from(await gradient.data());
        gradient.dispose();
        return values;
    } finally {
        computation.dispose();
        [x, picks].forEach((tensor) => tensor.dispose());
    }
}

// How many steps loss scaling skipped in a model (model/build/loss-scale.js), or null where it does
// not scale: each halves the scale, which no run of the zoo trains long enough to double. Read from
// its variables between its calls, as gw.precision reads them.
async function skippedIn(model) {
    const { built, runner, queue } = model[INTERNALS]();
    if (!built.graph.variables.has("optimizer/lossScale")) {
        return null;
    }
    const [scale] = await queue.enqueue(() => runner.variables.hostData("optimizer/lossScale"));
    return Math.round(Math.log2(DYNAMIC.initial / scale));
}

// The losses of `epochs` epochs of training `model` on `data`, batch by batch: of a model of
// several losses their sum, as the PyTorch side adds them (each weighs 1).
async function lossesOf(model, data, batch, epochs = 1) {
    const losses = [];
    const onBatchEnd = (_, logs) => void losses.push(logs.losses.reduce((sum, loss) => sum + loss, 0));
    await model.fit(datasetOf(data, batch), { epochs, "callbacks": { onBatchEnd } });
    return losses;
}

/**
 * Runs a model of the zoo on `resource` in `precision`: `make(options, { dtype })` makes it (with
 * `options` { resources, optimizer, compile }, those of create() it takes, and inputs of `dtype`:
 * float64 for a model in float64, which computes in float64 only from float64 inputs, float32
 * otherwise), and gives it `initial`, the PyTorch side's starting weights (a safetensors file), by
 * importWeights() of PyTorch's layout (with its option `conv1d`); `data` { predict:
 * { x }, step: { x, y }, run: { x, y } } the arrays, and `spec` the PyTorch side's (its step's
 * learning rate, its run's batch, epochs (1 by default) and optimizer, the weights whose changes it writes, and a
 * language model's: the length of what it writes, and `text`, the reference's prompt and tokens
 * written, and of a beam search its finished candidates; `predict.gradient`, the images' gradient
 * too). Gives { predictions, gradient, written, decoded,
 * searched, searchedAlong, loss, changes, types, state, losses, skipped }:
 * `written` the tokens written after `data.generate.x`, a prompt [1, steps] (or a list of the
 * model's inputs, the prompt at `spec.generate.input` and the others held), taking the best each
 * time, `decoded` the decoding pass's scores along `spec.generate.text` after the prompt (only
 * with that prompt), `searched` the tokens a beam search of `spec.generate.beams` writes there,
 * ended by `spec.generate.stop`, and `searchedAlong` the sums of log-probabilities along each of
 * `spec.generate.candidates`, the reference's finished ones (with `beams` alone); `changes` each chosen weight's {
 * shape, values, before }, its change in the step and its values before it; `types` each layer's
 * type; `state` the weights that are not trained (batch normalization's averages, which a model
 * keeps in float32 in any precision); `skipped` { step, run }, the steps that loss scaling
 * skipped in each (null where the model does not scale, as in any precision but float16).
 */
export async function runOn(resource, { make, initial, data: given, spec, precision, conv1d = false }) {
    const options = { "resources": [resource], "compile": precision === "float32" ? undefined : { precision } };
    const dtype = precision === "float64" ? "float64" : "float32";
    const data = dtype === "float64" ? inFloat64(given) : given;
    const result = {};
    const model = await make({ ...options, "optimizer": new gw.optimizers.SGD({ "learningRate": spec.step.learningRate, "form": "pytorch" }) }, { dtype });
    try {
        await importAll(model, initial, conv1d);
        const { layers } = model.summary();
        result.types = new Map(layers.map(({ name, type }) => [name, type]));
        result.state = new Set(layers.flatMap(({ weights }) => weights.filter(({ trainable }) => !trainable).map(({ name }) => name)));
        const chosen = chosenWeights(layers, result.types, spec.changes);
        const input = each(data.predict.x, tensorOf);
        // Of several inputs, predict() gives every output: the model's one is the first.
        const outputs = [await model.predict(input)].flat();
        result.predictions = Float64Array.from(await outputs[0].data());
        [input, outputs].flat().forEach((tensor) => tensor.dispose());
        if (spec.predict.gradient) {
            result.gradient = await gradientOf(model, data.predict.x, result.predictions.length / data.predict.x.shape[0]);
        }
        if (data.generate) {
            // The prompt, and of a model of several inputs the others, held, as arrays of one sequence.
            const given = [data.generate.x].flat();
            const at = spec.generate.input ?? 0;
            const inputs = given.length > 1 ? given.map((x, index) => (index === at ? null : Array.from(x.values))) : undefined;
            result.written = await model.generate(Array.from(given[at].values), { "length": spec.generate.length, "temperature": 0, ...(inputs ? { inputs } : {}) });
            result.decoded = await decodedAlong(model, spec.generate.text, given[at].values.length, inputs);
            if (spec.generate.beams) {
                result.searched = await model.generate(Array.from(given[at].values), { "length": spec.generate.length, "beams": spec.generate.beams, "stop": spec.generate.stop, ...(inputs ? { inputs } : {}) });
                result.searchedAlong = await sumsAlong(model, Array.from(given[at].values), spec.generate.candidates, inputs);
            }
        }
        const before = await weightsOf(model, chosen);
        [result.loss] = await lossesOf(model, data.step, countOf(data.step.y));
        const after = await weightsOf(model, chosen);
        result.changes = new Map([...after].map(([name, { shape, values }]) => {
            const was = before.get(name).values;
            return [name, { shape, "values": values.map((value, index) => value - was[index]), "before": was }];
        }));
        result.skipped = { "step": await skippedIn(model) };
    } finally {
        await model.dispose();
    }
    const trained = await make({ ...options, "optimizer": OPTIMIZERS[spec.run.optimizer.name](spec.run.optimizer) }, { dtype });
    try {
        await importAll(trained, initial, conv1d);
        result.losses = await lossesOf(trained, data.run, spec.run.batch, spec.run.epochs);
        result.skipped.run = await skippedIn(trained);
    } finally {
        await trained.dispose();
    }
    return result;
}
