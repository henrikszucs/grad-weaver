// gw.layers.Nested: a model inside another (docs/plans/done/2026-12-31-nested-models.md). The
// passes of the model it holds are copied node by node into the graph of the model that holds the
// layer (pass.js), its layers' names kept under the layer's ("<layer>/<name>"); its weights become
// variables of that model (weights.js), which start from the held model's values as kept, read
// when that model is created (model/build/nested.js). The layer reads the held model through
// NESTED_SIDE, which a model implements (model/nested-side.js), so that nothing here imports the
// model's modules. This file is the folder's surface: the class, its options and checks.

import { formatShape } from "../../core/graph/shape.js";
import { Layer, layerState } from "../layer.js";
import { notStepwise, requireBoolean } from "../options.js";
import { copyPass } from "./pass.js";
import { declareWeights } from "./weights.js";

/** Internal: the side of a model that a Nested layer reads, model[NESTED_SIDE](layer) (model/nested-side.js). */
export const NESTED_SIDE = Symbol("gradweaver.model.nested");

/**
 * A model inside another: the passes of `model` as a layer, its weights the outer model's own,
 * named "<layer>/<name>", copied from it when the outer model is created. It takes one input per
 * input of the model that its outputs need, in the model's order.
 */
export class Nested extends Layer {
    static typeName = "nested";
    static className = "Nested";
    static options = ["model", "outputs", "training"];

    /**
     * @param options the layer options (but "shape" and "dtype"), and
     * - model:     the model it holds, made by gw.model.create() or gw.model.import()
     * - outputs:   the layers whose outputs it gives, by their names in the model as its summary()
     *              lists them: the model cut after them. Default: the model's outputs.
     * - trainable: true (the default), false, or a function of a weight's name in the model: which
     *              of the weights it could train train (model/nested-side.js)
     * - training:  whether a training step runs the model's training pass, or its inference pass.
     *              Default: false where `trainable` is false, else true.
     */
    constructor(options = {}) {
        const trainable = options?.trainable;
        // The layer itself is frozen by false alone: a function chooses among its weights.
        super(trainable === undefined || typeof trainable === "boolean" ? options : { ...options, "trainable": true });
        if (trainable !== undefined && typeof trainable !== "boolean" && typeof trainable !== "function") {
            throw new TypeError(`Layer "${this.name}": "trainable" must be true, false, or a function of a weight's name that returns true or false.`);
        }
        if (options.shape !== undefined || options.dtype !== undefined) {
            throw new TypeError(`Layer "${this.name}": a Nested layer takes no "shape" or "dtype": it is connected to the values that the model it holds takes.`);
        }
        if (typeof options.model?.[NESTED_SIDE] !== "function") {
            throw new TypeError(`Layer "${this.name}": "model" must be a model, made by gw.model.create() or gw.model.import().`);
        }
        this.model = options.model;
        this.ends = endsOf(this, options.outputs);
        this.trains = trainable ?? true;
        this.training = options.training === undefined ? this.trains !== false : requireBoolean(this, "training", options.training);
        // What build() made of the model, for call(): its plan, the inputs it takes and the weights.
        this.held = null;
    }

    build() {
        const { building } = layerState(this);
        const side = this.model[NESTED_SIDE](this);
        const plan = side.plan(this.ends);
        const prefix = building.prefix ?? this.name;
        // Frozen by a layer that holds this one (TimeDistributed), or by `trainable`.
        const rule = this.trainable ? this.trains : false;
        this.held = { side, plan, prefix, "needed": plan.inputs.filter((input) => input.needed), "weights": declareWeights(this, building, plan, prefix, rule) };
    }

    call(inputs, ops, context) {
        const { held } = this;
        requireInputs(this, held.needed, inputs);
        return copyPass(this, held, inputs, ops, context);
    }

    decode() {
        throw notStepwise(this, "holds a model, which a model that generates does not run a step at a time yet");
    }
}

// The option `outputs`: layer names, or undefined for the model's outputs (null).
function endsOf(layer, outputs) {
    if (outputs === undefined) {
        return null;
    }
    if (!Array.isArray(outputs) || outputs.length === 0 || !outputs.every((name) => typeof name === "string" && name !== "")) {
        throw new TypeError(`Layer "${layer.name}": "outputs" must be an array of layer names of the model it holds, as its summary() lists them.`);
    }
    if (new Set(outputs).size !== outputs.length) {
        throw new TypeError(`Layer "${layer.name}": "outputs" names a layer twice.`);
    }
    return [...outputs];
}

// Checks the values a Nested layer is called on: one per input of the model that it needs
// (`needed`, model/nested-side.js), of its shape and dtype.
function requireInputs(layer, needed, inputs) {
    const names = needed.map(({ name }) => `"${name}"`).join(", ");
    if (inputs.length !== needed.length) {
        throw new RangeError(`Layer "${layer.name}" takes ${needed.length} input(s), one for each input of the model it holds that its outputs use (${names}), but ${inputs.length} are connected to it.`);
    }
    needed.forEach(({ name, value }, position) => {
        const given = inputs[position];
        if (given.shape.length !== value.shape.length || given.shape.some((dimension, axis) => dimension !== value.shape[axis])) {
            throw new RangeError(`Layer "${layer.name}": its input ${position} is the model's input "${name}", which takes values of shape ${formatShape(value.shape)}, but got ${formatShape(given.shape)}.`);
        }
        if (given.dtype !== value.dtype) {
            throw new TypeError(`Layer "${layer.name}": its input ${position} is the model's input "${name}", which takes ${value.dtype} values, but got ${given.dtype}.`);
        }
    });
}
