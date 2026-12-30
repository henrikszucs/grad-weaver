// A training loop of one's own over a model (docs/plans/done/2026-12-30-training-loops-over-models.md),
// for its unit tests (tests/unit/ops/computation-training*.test.js) and its GPU cases
// (cases/webgpu/computation-training.js): networks of every kind of layer that training goes
// through; two copies of one model, loaded from one checkpoint of it, one trained by fit() and one
// by a Computation that writes fit()'s step out (the training pass, ops.loss(), ops.gradients() of
// ops.weights(), ops.update()), on the same batches; and what tells whether they agree: every
// variable that a model keeps (its weights, masters and optimizer state) and its count of training
// steps. Free of Node, as the GPU cases run in a browser too.

import gw from "../../src/index.js";
import { copiesOf } from "../../src/model/values.js";
import { MODEL_SIDE } from "../../src/ops/eager/models.js";
import { KINDS, numbers } from "./computation-models.js";
import { exportBytes } from "./models.js";

const { layers } = gw;

// A layer that adds a term of its weight to the objective, reading the weight three times in the
// training pass (addLoss() of a layer's own).
class Scale extends layers.Layer {
    build([shape]) {
        this.factor = this.addVariable("factor", [shape.at(-1)], { "initializer": new gw.initializers.Constant({ "value": 0.9 }) });
    }

    call([x], ops, context) {
        if (context.training) {
            context.addLoss(ops.mul(0.01, ops.reduceSum(ops.mul(ops.read(this.factor), ops.read(this.factor)))));
        }
        return ops.mul(x, ops.read(this.factor));
    }
}

// name -> (dtype) => { inputs, outputs, shapes }: KINDS (computation-models.js), and networks of what
// only training does: dropout, regularizers and a term of a layer's own, a layer shared by two inputs.
export const NETWORKS = {
    ...KINDS,
    "dropout": (dtype) => {
        const input = new layers.Input({ "shape": [6], dtype });
        const hidden = new layers.Dense({ "units": 8, "activation": "relu" }).connect(input);
        const dropped = new layers.Dropout({ "rate": 0.3 }).connect(hidden);
        return { "inputs": [input], "outputs": [new layers.Dense({ "units": 3 }).connect(dropped)], "shapes": [[6]] };
    },
    "regularized": (dtype) => {
        const input = new layers.Input({ "shape": [6], dtype });
        const hidden = new layers.Dense({ "units": 5, "activation": "tanh", "kernelRegularizer": new gw.regularizers.L2({ "l2": 0.01 }), "biasRegularizer": new gw.regularizers.L1({ "l1": 0.01 }) }).connect(input);
        const scaled = new Scale().connect(hidden);
        return { "inputs": [input], "outputs": [new layers.Dense({ "units": 2 }).connect(scaled)], "shapes": [[6]] };
    },
    "shared": (dtype) => {
        const first = new layers.Input({ "shape": [4], dtype });
        const second = new layers.Input({ "shape": [4], dtype });
        const shared = new layers.Dense({ "units": 3, "activation": "tanh" });
        const joined = new layers.Concatenate().connect(shared.connect(first), shared.share().connect(second));
        return { "inputs": [first, second], "outputs": [new layers.Dense({ "units": 2 }).connect(joined)], "shapes": [[4], [4]] };
    }
};

/**
 * A model of the network `kind`, its losses mean squared errors (`losses` in their place), with
 * `optimizer` (default Adam at 0.01) and the options of gw.model.create() in `options`; in
 * `dtype` other than float32, its precision plan (as trainedModel() of computation-models.js).
 */
export function modelOf(kind, { dtype = "float32", optimizer = undefined, losses = undefined, ...options } = {}) {
    const network = NETWORKS[kind](dtype);
    return gw.model.create({
        "inputs": network.inputs,
        "outputs": network.outputs,
        "losses": losses ?? network.outputs.map(() => new gw.losses.MeanSquaredError()),
        "optimizer": optimizer ?? new gw.optimizers.Adam({ "learningRate": 0.01 }),
        ...(dtype === "float32" ? {} : { "compile": { "precision": dtype } }),
        ...options
    });
}

/**
 * Two copies of `model` (disposed after), loaded from a checkpoint of it with `options` (those of
 * gw.model.import(): resources, compile): { fitted, looped }.
 */
export async function twins(model, options = {}) {
    try {
        const bytes = await exportBytes(model, { "optimizer": true });
        return { "fitted": await gw.model.import(bytes, options), "looped": await gw.model.import(bytes, options) };
    } finally {
        await model.dispose();
    }
}

/** Tensors of the inputs of a network of `kind`, `batch` samples from `seed`, in `dtype`. */
export function inputsFor(kind, batch, seed, dtype = "float32") {
    const { shapes } = NETWORKS[kind](dtype);
    return shapes.map((shape, position) => {
        const size = shape.reduce((product, dimension) => product * dimension, batch);
        return new gw.data.Tensor(numbers(size, seed + position), [batch, ...shape], { dtype });
    });
}

/**
 * `count` batches of `batch` samples of the network `kind`, from `seed`: [{ x, y }], tensors of the
 * inputs and of a target per output, of the shapes of `model`'s outputs (float64 for a float64
 * model, else float32).
 */
export async function batchesOf(model, kind, { count = 3, batch = 4, seed = 1, dtype = "float32" } = {}) {
    const batches = [];
    for (let step = 0; step < count; step++) {
        const x = inputsFor(kind, batch, seed + 10 * step, dtype);
        const outputs = await model.predict(x);
        const y = outputs.map((output, position) => {
            const size = output.shape.reduce((product, dimension) => product * dimension, 1);
            return new gw.data.Tensor(numbers(size, seed + 10 * step + 5 + position), [...output.shape], { "dtype": dtype === "float64" ? "float64" : "float32" });
        });
        outputs.forEach((output) => output.dispose());
        batches.push({ x, y });
    }
    return batches;
}

/** Frees the tensors of batchesOf(). */
export function disposeBatches(batches) {
    batches.forEach(({ x, y }) => [...x, ...y].forEach((tensor) => tensor.dispose()));
}

/** Trains `model` by fit() on `batches`, one step each, in their order. */
export async function fitOn(model, batches) {
    const size = batches[0].x[0].shape[0];
    const values = await Promise.all(batches.map(async ({ x, y }) => ({ "x": await Promise.all(x.map((tensor) => tensor.data())), "y": await Promise.all(y.map((tensor) => tensor.data())) })));
    const sample = (tensor, data, k) => {
        const length = tensor.shape.slice(1).reduce((product, dimension) => product * dimension, 1);
        return new gw.data.Tensor(data.slice(k * length, (k + 1) * length), tensor.shape.slice(1), { "dtype": tensor.dtype });
    };
    const dataset = new gw.data.Dataset(async (index) => {
        const step = Math.floor(index / size);
        const k = index % size;
        const { x, y } = batches[step];
        return { "x": x.map((tensor, position) => sample(tensor, values[step].x[position], k)), "y": y.map((tensor, position) => sample(tensor, values[step].y[position], k)) };
    }, { "batch": size });
    dataset.add(...Array.from({ "length": size * batches.length }, (_, index) => index));
    await model.fit(dataset, { "epochs": 1 });
}

/**
 * A Computation that writes out fit()'s training step of `model`, of `inputs` model inputs: its
 * run takes the inputs, then a target per output, and gives the objective.
 */
export function loopOf(model, inputs) {
    return new gw.ops.Computation({
        "models": [model],
        "call": (ops, ...given) => {
            const outputs = ops.predict(model, given.slice(0, inputs), { "training": true });
            const loss = ops.loss(model, outputs, given.slice(inputs));
            ops.update(model, ops.gradients(loss, ops.weights(model)));
            return [loss];
        }
    });
}

/** Trains `model` by loopOf() on `batches`, a run each, in their order: the objectives, numbers. */
export async function loopOn(model, batches) {
    const loop = loopOf(model, batches[0].x.length);
    try {
        const losses = [];
        for (const { x, y } of batches) {
            const [loss] = await loop.run([...x, ...y]);
            losses.push((await loss.data())[0]);
            loss.dispose();
        }
        return losses;
    } finally {
        loop.dispose();
    }
}

/** The checkpoint of a model, bytes: its weights, masters, optimizer state and training counters. */
export const checkpointOf = (model) => exportBytes(model, { "optimizer": true });

/**
 * What a model keeps of its training: { step, variables }, its count of training steps, and every
 * variable of its graph as its store holds it (weights, masters, optimizer state; a model without
 * metrics), by name, typed arrays.
 */
export async function trainingState(model) {
    const side = model[MODEL_SIDE]();
    const names = [...side.trainingPass().graph.variables.keys()];
    const read = await side.storeOf("declared");
    try {
        const copies = await copiesOf(read.store, names);
        return { "step": side.randomStep(), "variables": Object.fromEntries(names.map((name, index) => [name, copies[index]])) };
    } finally {
        read.dispose();
    }
}

/** The weights of a model by name, typed arrays (getWeights(), with `options`). */
export async function weightValues(model, options = {}) {
    const weights = await model.getWeights(options);
    const values = {};
    for (const [name, tensor] of Object.entries(weights)) {
        values[name] = await tensor.data();
        tensor.dispose();
    }
    return values;
}
