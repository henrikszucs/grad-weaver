// Models inside others (gw.layers.Nested, docs/plans/done/2026-12-31-nested-models.md), for the
// unit tests (tests/unit/layers/nested*.test.js) and the GPU cases (cases/webgpu/nested-models.js):
// a model of one Nested layer over a model, with an input per input of the held model that it
// takes; the same layers in one model and nested beside a new last layer, with their batches; the
// weights of a model by name, typed arrays; and the outputs of predict() as typed arrays. Free of
// Node, as the GPU cases run in a browser too.

import gw from "../../src/index.js";
import { NESTED_SIDE } from "../../src/layers/nested/index.js";
import { numbers } from "./computation-models.js";

/**
 * The inputs that a Nested layer over `model` with `outputs` (layer names, or undefined) takes, and
 * the number of its outputs: { inputs: [{ name, shape (without the batch), dtype }], outputs }.
 */
export function heldShape(model, outputs = undefined) {
    const plan = model[NESTED_SIDE]({ "name": "probe" }).plan(outputs ?? null);
    const inputs = plan.inputs.filter((input) => input.needed).map(({ name, value }) => ({ name, "shape": value.shape.slice(1), "dtype": value.dtype }));
    return { inputs, "outputs": plan.passes.inference.ends.length };
}

/**
 * A model of one Nested layer named `name` (default "held") over `model`, with the layer's other
 * options in `options`; a model input per input of `model` it takes, and its outputs the layer's,
 * each with a mean squared error. `create`: options of gw.model.create() (an `optimizer`, default
 * SGD at 0.05; `resources`, `compile`). With `head` (a function of the layer, returning a layer), the
 * model's output is what it returns.
 */
export async function nestedModel(model, options = {}, { name = "held", head = null, ...create } = {}) {
    let shape;
    try {
        shape = heldShape(model, options.outputs);
    } catch {
        // Outputs the layer refuses: the model's create() says why.
        shape = heldShape(model);
    }
    const inputs = shape.inputs.map((input) => new gw.layers.Input(input));
    const layer = new gw.layers.Nested({ name, model, ...options }).connect(...inputs);
    const outputs = head !== null ? [head(layer)] : Array.from({ "length": shape.outputs }, (_, index) => (index === 0 ? layer : layer.output(index)));
    return gw.model.create({
        inputs,
        outputs,
        "losses": outputs.map(() => new gw.losses.MeanSquaredError()),
        "optimizer": new gw.optimizers.SGD({ "learningRate": 0.05 }),
        ...create
    });
}

/**
 * create()'s inputs and outputs of a network of a Dense layer "a", batch normalization "bn" and a
 * Dense layer "b", on an input "x" of 6 numbers; with `head`, a Dense layer "head" of 3 after them.
 */
export function bodyOf(head) {
    const input = new gw.layers.Input({ "name": "x", "shape": [6] });
    const normal = new gw.layers.BatchNormalization({ "name": "bn" }).connect(new gw.layers.Dense({ "name": "a", "units": 8, "activation": "tanh" }).connect(input));
    const top = new gw.layers.Dense({ "name": "b", "units": 5, "activation": "relu" }).connect(normal);
    return { "inputs": [input], "outputs": [head ? new gw.layers.Dense({ "name": "head", "units": 3 }).connect(top) : top] };
}

/**
 * Two models of the same layers and weights: `flat`, bodyOf(true) in one model, and `outer`, the
 * layers of bodyOf(false) (the model `held`) in a Nested layer "body" (with the layer's `options`)
 * beside the same "head". `create`: more options of gw.model.create() for the three (a function, to
 * make an optimizer for each; default Adam at 0.01); `heldCreate` and `outerCreate` replace some for
 * `held` and for `outer` (a distribution's layers, which `flat` names otherwise).
 */
export async function flatAndNested({ create = () => ({}), options = {}, heldCreate = {}, outerCreate = {} } = {}) {
    const common = () => ({ "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), ...create() });
    const flat = await gw.model.create({ ...bodyOf(true), ...common() });
    const held = await gw.model.create({ ...bodyOf(false), ...common(), ...heldCreate });
    // The masters, where a precision plan gives the weights some.
    const start = await flat.getWeights({ "weights": "master" });
    await held.setWeights(Object.fromEntries(Object.entries(start).filter(([name]) => !name.startsWith("head/"))));
    const outer = await nestedModel(held, options, { "name": "body", "head": (layer) => new gw.layers.Dense({ "name": "head", "units": 3 }).connect(layer), ...common(), ...outerCreate });
    await outer.setWeights({ "head/kernel": start["head/kernel"], "head/bias": start["head/bias"] });
    Object.values(start).forEach((tensor) => tensor.dispose());
    return { flat, held, outer };
}

/**
 * The name in `outer` of flatAndNested() of what is named `name` in `flat`: a weight of the body
 * under "body/", in an optimizer's state too ("optimizer/body/a/kernel/m"); other names as they are.
 */
export function inBody(name) {
    const weight = (each) => (/^(a|bn|b)\//.test(each) ? `body/${each}` : each);
    return name.startsWith("optimizer/") ? `optimizer/${weight(name.slice("optimizer/".length))}` : weight(name);
}

/** Batches of { x, y } for flatAndNested()'s models: `count` of 4 samples, from `seed`. */
export function bodyBatches(count, seed = 50) {
    return Array.from({ "length": count }, (_, step) => ({
        "x": [new gw.data.Tensor(numbers(24, seed + step), [4, 6])],
        "y": [new gw.data.Tensor(numbers(12, seed + 20 + step), [4, 3])]
    }));
}

/** The weights of `model` by name (getWeights() with `options`), typed arrays. */
export async function weightsOf(model, options = {}) {
    const weights = await model.getWeights(options);
    const values = {};
    for (const [name, tensor] of Object.entries(weights)) {
        values[name] = await tensor.data();
        tensor.dispose();
    }
    return values;
}

/** The outputs of `model.predict(inputs, options)`, typed arrays, one per output. */
export async function predictionsOf(model, inputs, options = {}) {
    const outputs = await model.predict(inputs, options);
    const list = Array.isArray(outputs) ? outputs : [outputs];
    const values = await Promise.all(list.map((tensor) => tensor.data()));
    list.forEach((tensor) => tensor.dispose());
    return values;
}
