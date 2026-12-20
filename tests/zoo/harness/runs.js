// A model of the zoo on one resource, as its test describes it, each time from the PyTorch side's
// starting weights: its predictions on a batch; one training step of SGD, its loss and each
// weight's change (in float64); and a short run's losses, step by step, with the model's own
// optimizer. On the batches the PyTorch side takes, in the same order.

import gw from "../../../src/index.js";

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

// A dataset of the samples of `x` (one array, or one an input) and `y`, in their order, in batches.
function datasetOf({ x, y }, batch) {
    const sample = async (index) => ({ "x": each(x, (array) => sampleOf(array, index)), "y": sampleOf(y, index) });
    const dataset = new gw.data.Dataset(sample, { batch });
    dataset.add(...Array.from({ "length": y.shape[0] }, (_, index) => index));
    return dataset;
}

// The learning rate of a run's optimizer: a number, or its `schedule` (CosineDecay's options).
const rateOf = ({ learningRate, schedule }) => (schedule ? new gw.optimizers.schedules.CosineDecay(schedule) : learningRate);

// The optimizers a run may take, from its settings (as python/zoo.py makes PyTorch's).
const OPTIMIZERS = {
    "sgd": (settings) => new gw.optimizers.SGD({ "learningRate": rateOf(settings), "momentum": settings.momentum ?? 0 }),
    "adamw": ({ beta1 = 0.9, beta2 = 0.999, epsilon, weightDecay, ...rate }) => new gw.optimizers.AdamW({ "learningRate": rateOf(rate), beta1, beta2, epsilon, weightDecay })
};

// The model's weights by name, each { shape, values } in float64: the masters, where a weight has
// one (a 16-bit model's), which are what the optimizer changes, as PyTorch's autocast keeps its
// parameters in float32.
async function weightsOf(model) {
    const weights = await model.getWeights({ "weights": "master" });
    const entries = [];
    for (const [name, tensor] of Object.entries(weights)) {
        entries.push([name, { "shape": [...tensor.shape], "values": Float64Array.from(await tensor.data()) }]);
        tensor.dispose();
    }
    return new Map(entries);
}

// The losses of one epoch of training `model` on `data`, batch by batch.
async function lossesOf(model, data, batch) {
    const losses = [];
    await model.fit(datasetOf(data, batch), { "epochs": 1, "callbacks": { "onBatchEnd": (_, logs) => void losses.push(logs.losses[0]) } });
    return losses;
}

/**
 * Runs a model of the zoo on `resource` in `precision`: `make(options, { dtype })` makes it (with
 * `options` { resources, optimizer, compile }, those of create() it takes, and inputs of `dtype`:
 * float64 for a model in float64, which computes in float64 only from float64 inputs, float32
 * otherwise), `initial` is the PyTorch side's starting weights (a safetensors file), `data` {
 * predict: { x }, step: { x, y }, run: { x, y } } the arrays, and `spec` the PyTorch side's (its
 * step's learning rate, its run's batch and optimizer). Gives { predictions, loss, changes, types,
 * state, losses }: `changes` each weight's { shape, values, before }, its change in the step and
 * its values before it; `types` each layer's type; `state` the weights that are not trained (batch
 * normalization's averages, which a model keeps in float32 in any precision).
 */
export async function runOn(resource, { make, initial, data: given, spec, precision }) {
    const options = { "resources": [resource], "compile": precision === "float32" ? undefined : { precision } };
    const dtype = precision === "float64" ? "float64" : "float32";
    const data = dtype === "float64" ? inFloat64(given) : given;
    const result = {};
    const model = await make({ ...options, "optimizer": new gw.optimizers.SGD({ "learningRate": spec.step.learningRate }) }, { dtype });
    try {
        await model.importWeights(initial, { "layout": "pytorch" });
        const input = each(data.predict.x, tensorOf);
        // Of several inputs, predict() gives every output: the model's one is the first.
        const outputs = [await model.predict(input)].flat();
        result.predictions = Float64Array.from(await outputs[0].data());
        [input, outputs].flat().forEach((tensor) => tensor.dispose());
        const before = await weightsOf(model);
        [result.loss] = await lossesOf(model, data.step, data.step.y.shape[0]);
        const after = await weightsOf(model);
        result.changes = new Map([...after].map(([name, { shape, values }]) => {
            const was = before.get(name).values;
            return [name, { shape, "values": values.map((value, index) => value - was[index]), "before": was }];
        }));
        const { layers } = model.summary();
        result.types = new Map(layers.map(({ name, type }) => [name, type]));
        result.state = new Set(layers.flatMap(({ weights }) => weights.filter(({ trainable }) => !trainable).map(({ name }) => name)));
    } finally {
        await model.dispose();
    }
    const trained = await make({ ...options, "optimizer": OPTIMIZERS[spec.run.optimizer.name](spec.run.optimizer) }, { dtype });
    try {
        await trained.importWeights(initial, { "layout": "pytorch" });
        result.losses = await lossesOf(trained, data.run, spec.run.batch);
    } finally {
        await trained.dispose();
    }
    return result;
}
