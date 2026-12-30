// Models that a Computation runs with ops.predict() (docs/plans/done/2026-12-30-models-in-computations.md),
// for its unit tests (tests/unit/ops/computation-models*.test.js) and its GPU cases
// (cases/webgpu/computation-models.js): one network of each kind of layer that a prediction goes
// through, built on given resources and in a given dtype, trained a little so that batch
// normalization's statistics are not its starting ones; numbers from a seed to feed them; and
// the values of ops.predict() beside predict()'s. Free of Node, as the GPU cases run in a browser too.

import gw from "../../src/index.js";
import { Random } from "../../src/core/random.js";

const { layers } = gw;

/** `count` numbers from a seed, normally distributed. */
export function numbers(count, seed) {
    const random = new Random(seed, "computation-models");
    return Array.from({ "length": count }, () => random.normal());
}

// name -> (dtype) => { inputs, outputs, shapes }: the layers of a network, and the shape of each
// input without the batch dimension.
export const KINDS = {
    // Dense layers, and a reshape through the batch dimension: a shape attribute of the batch.
    "dense": (dtype) => {
        const input = new layers.Input({ "shape": [6], dtype });
        const hidden = new layers.Dense({ "units": 8, "activation": "tanh" }).connect(input);
        const folded = new layers.Reshape({ "targetShape": [2, 4] }).connect(hidden);
        const flat = new layers.Flatten().connect(folded);
        return { "inputs": [input], "outputs": [new layers.Dense({ "units": 3 }).connect(flat)], "shapes": [[6]] };
    },
    // A convolution, batch normalization (its moving statistics) and pooling.
    "convolution": (dtype) => {
        const input = new layers.Input({ "shape": [6, 6, 2], dtype });
        const convolved = new layers.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same" }).connect(input);
        const normalized = new layers.BatchNormalization().connect(convolved);
        const active = new layers.Activation({ "activation": "tanh" }).connect(normalized);
        const pooled = new layers.MaxPooling2D({ "poolSize": 2 }).connect(active);
        const mean = new layers.GlobalAveragePooling2D().connect(pooled);
        return { "inputs": [input], "outputs": [new layers.Dense({ "units": 3 }).connect(mean)], "shapes": [[6, 6, 2]] };
    },
    // Self-attention and layer normalization over a sequence.
    "attention": (dtype) => {
        const input = new layers.Input({ "shape": [5, 4], dtype });
        const attended = new layers.MultiHeadAttention({ "heads": 2, "keyDim": 3 }).connect(input);
        const normalized = new layers.LayerNormalization().connect(attended);
        return { "inputs": [input], "outputs": [new layers.Dense({ "units": 2, "activation": "tanh" }).connect(normalized)], "shapes": [[5, 4]] };
    },
    // An LSTM over a sequence, its last state.
    "recurrent": (dtype) => {
        const input = new layers.Input({ "shape": [4, 3], dtype });
        const state = new layers.LSTM({ "units": 5 }).connect(input);
        return { "inputs": [input], "outputs": [new layers.Dense({ "units": 2 }).connect(state)], "shapes": [[4, 3]] };
    },
    // Two inputs, of which the second output alone reads the second, and two outputs.
    "two": (dtype) => {
        const first = new layers.Input({ "shape": [3], dtype });
        const second = new layers.Input({ "shape": [2], dtype });
        const hidden = new layers.Dense({ "units": 4, "activation": "tanh" }).connect(first);
        const joined = new layers.Concatenate().connect(hidden, second);
        return { "inputs": [first, second], "outputs": [new layers.Dense({ "units": 2 }).connect(hidden), new layers.Dense({ "units": 1 }).connect(joined)], "shapes": [[3], [2]] };
    }
};

/** Tensors of the inputs of a network of `kind`, `batch` samples from `seed`, in `dtype`. */
export function inputsOf(kind, batch, seed, dtype = "float32") {
    const { shapes } = KINDS[kind](dtype);
    return shapes.map((shape, position) => {
        const size = shape.reduce((product, dimension) => product * dimension, batch);
        return new gw.data.Tensor(numbers(size, seed + position), [batch, ...shape], { dtype });
    });
}

/**
 * A model of `kind`, its losses mean squared errors, trained for an epoch on 8 samples so that its
 * weights and batch normalization's statistics have moved from their starts.
 * - dtype:     of its inputs, and its compile.precision where `compile` gives none (float32 by default)
 * - resources, compile, distribution: as gw.model.create()'s
 * - optimizer: default SGD with a rate of 0.05
 */
export async function trainedModel(kind, { dtype = "float32", resources, compile = undefined, distribution = undefined, optimizer = undefined } = {}) {
    const network = KINDS[kind](dtype);
    const model = await gw.model.create({
        ...(resources ? { resources } : {}),
        ...(distribution ? { distribution } : {}),
        "inputs": network.inputs,
        "outputs": network.outputs,
        "losses": network.outputs.map(() => new gw.losses.MeanSquaredError()),
        "optimizer": optimizer ?? new gw.optimizers.SGD({ "learningRate": 0.05 }),
        "compile": compile ?? (dtype === "float32" ? {} : { "precision": dtype })
    });
    const inputs = inputsOf(kind, 8, 100, dtype);
    const targets = await model.predict(inputs);
    const [given, wanted] = [await Promise.all(inputs.map((tensor) => tensor.data())), await Promise.all(targets.map((tensor) => tensor.data()))];
    // Each sample's target is its prediction negated, so that training moves every weight.
    const dataset = new gw.data.Dataset(async (k) => ({
        "x": inputs.map((tensor, position) => sample(tensor, given[position], k, 1, tensor.dtype)),
        "y": targets.map((tensor, position) => sample(tensor, wanted[position], k, -1, dtype === "float64" ? "float64" : "float32"))
    }), { "batch": 4 });
    dataset.add(...Array.from({ "length": 8 }, (_, k) => k));
    try {
        await model.fit(dataset, { "epochs": 1 });
    } finally {
        [...inputs, ...targets].forEach((tensor) => tensor.dispose());
    }
    return model;
}

// Sample k of a tensor of samples (its values), without the batch dimension, times `scale`, in `dtype`.
function sample(tensor, values, k, scale, dtype) {
    const size = tensor.shape.slice(1).reduce((product, dimension) => product * dimension, 1);
    return new gw.data.Tensor(values.slice(k * size, (k + 1) * size).map((value) => value * scale), tensor.shape.slice(1), { dtype });
}

/**
 * The values of every output of `model` on `inputs` (tensors): by ops.predict() in a Computation,
 * and by predict(), each with `options` (predict()'s, { weights }). Resolves to { computed,
 * predicted }, typed arrays per output, and the dtypes and resources of the Computation's results.
 */
export async function bothPredictions(model, inputs, options = {}) {
    const computation = new gw.ops.Computation({ "models": [model], "call": (ops, ...given) => ops.predict(model, given, options) });
    try {
        const results = await computation.run(inputs);
        const predicted = await model.predict(inputs, options);
        const values = async (tensors) => Promise.all(tensors.map((tensor) => tensor.data()));
        const both = { "computed": await values(results), "predicted": await values(predicted), "dtypes": results.map((tensor) => tensor.dtype), "resources": results.map((tensor) => tensor.resource) };
        [...results, ...predicted].forEach((tensor) => tensor.dispose());
        return both;
    } finally {
        computation.dispose();
    }
}
