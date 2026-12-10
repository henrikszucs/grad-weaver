// Helpers of the layer tests: a model of layers in a row and its predictions, the outputs of one
// step's training and inference passes as the interpreter runs them, with the variables after the
// step, and one layer of several inputs in the interpreter, its variables at hand.

import gw from "../../src/index.js";
import { run } from "../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../src/core/tensor/index.js";
import { buildModel, RANDOM_STEP } from "../../src/model/build/index.js";

const parts = () => ({ "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });

/** A model of `layers` in a row after an input of `shape`, which is not trained. */
export async function chain(shape, ...layers) {
    const input = new gw.layers.Input({ shape });
    let last = input;
    for (const layer of layers) {
        last = layer.connect(last);
    }
    return gw.model.create({ "inputs": [input], "outputs": [last], ...parts() });
}

/** A model of inputs of `shapes` (and `dtypes`) whose output `make(...inputs)` gives. */
export async function joined(shapes, make, dtypes = []) {
    const inputs = shapes.map((shape, index) => new gw.layers.Input({ shape, "dtype": dtypes[index] ?? "float32" }));
    return gw.model.create({ inputs, "outputs": [make(...inputs)], ...parts() });
}

/**
 * The prediction of a model of one output: `{ shape, dtype, values }`. `inputs` is one
 * [values, shape, dtype?] for each input of the model.
 */
export async function predict(model, ...inputs) {
    const tensors = inputs.map(([values, shape, dtype = "float32"]) => new gw.data.Tensor(values, shape, { dtype }));
    const predicted = await model.predict(tensors.length === 1 ? tensors[0] : tensors);
    const output = Array.isArray(predicted) ? predicted[0] : predicted;
    const result = { "shape": output.shape, "dtype": output.dtype, "values": Array.from(await output.data()) };
    [...tensors, output].forEach((tensor) => tensor.dispose());
    return result;
}

/**
 * The output of `layers` (in a row after an input of `shape`) in the training pass and in the
 * inference pass of one step (`step`), without training; and the variables after the step's
 * assignments (`after`, by name). Values of the variables can be given by name.
 */
export function passes(shape, layers, values, batchShape, { step = 0, dtype = "float32", variables = {} } = {}) {
    const input = new gw.layers.Input({ shape, dtype });
    let last = input;
    for (const layer of layers) {
        last = layer.connect(last);
    }
    const built = buildModel({ "inputs": [input], "outputs": [last], ...parts() });
    try {
        const feeds = { [built.inputNames[0]]: new Tensor(values, batchShape, { dtype }) };
        if (built.graph.inputs.has(RANDOM_STEP)) {
            feeds[RANDOM_STEP] = new Tensor([step], [], { "dtype": "uint32" });
        }
        const store = new VariableStore(built.graph);
        for (const [name, data] of Object.entries(variables)) {
            store.set(name, Float32Array.from(data));
        }
        const fetches = [built.parts.outputs.training[0], built.parts.outputs.inference[0]];
        const [training, inference] = run(built.graph, { feeds, fetches, "variables": store, "assign": built.parts.trainingAssigns });
        const result = {
            "shape": training.shape,
            "dtype": training.dtype,
            "training": Array.from(training[VALUES]),
            "inference": Array.from(inference[VALUES]),
            "after": Object.fromEntries([...built.graph.variables.keys()].map((name) => [name, Array.from(store.get(name).data)]))
        };
        [training, inference, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
        return result;
    } finally {
        built.release();
    }
}

/**
 * One layer connected to inputs of `shapes` (without the batch dimension) and `dtypes`, built
 * into a model that is not trained, its variables in a store. run() gives its output, `{ shape,
 * values }`, in the inference pass (or with `training` the training pass of `step`) for a batch of
 * samples, each input's given flat; weight(name) and setWeight(name, values) read and set one of
 * its variables by its short name ("query/kernel"), and variables() gives them all, by their full
 * names, with their shapes. release() frees the model.
 */
export function layerOn(layer, shapes, dtypes = []) {
    const dtypeOf = (index) => dtypes[index] ?? "float32";
    const inputs = shapes.map((shape, index) => new gw.layers.Input({ shape, "dtype": dtypeOf(index) }));
    layer.connect(...inputs);
    const built = buildModel({ inputs, "outputs": [layer], ...parts() });
    const store = new VariableStore(built.graph);
    return {
        "weight": (name) => Array.from(store.get(`${layer.name}/${name}`).data),
        "setWeight": (name, values) => store.set(`${layer.name}/${name}`, Float32Array.from(values)),
        // Every variable of the layer: { <full name>: { shape, values } }.
        "variables": () => Object.fromEntries([...built.graph.variables.values()].filter(({ name }) => name.startsWith(`${layer.name}/`))
            .map(({ name, shape }) => [name, { "shape": [...shape], "values": Array.from(store.get(name).data) }])),
        run(samples, batch, { training = false, step = 0 } = {}) {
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
