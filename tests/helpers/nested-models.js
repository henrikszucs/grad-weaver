// Models inside others (gw.layers.Nested, docs/plans/2026-12-31-nested-models.md), for the unit
// tests (tests/unit/layers/nested*.test.js) and the GPU cases (cases/webgpu/nested-models.js): a
// model of one Nested layer over a model, with an input per input of the held model that it takes;
// the weights of a model by name, typed arrays; and the outputs of predict() as typed arrays. Free
// of Node, as the GPU cases run in a browser too.

import gw from "../../src/index.js";
import { NESTED_SIDE } from "../../src/layers/nested/index.js";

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
