// The basic layers: Input (a model input), Flatten (each sample becomes one row of values)
// and Dense (a fully connected layer, on the last axis; with `tiedTo`, its kernel is an Embedding
// layer's table, transposed).

import { resolve as resolveActivation } from "../activations/index.js";
import { isBatch } from "../core/graph/batch.js";
import { formatShape, sizeOf } from "../core/graph/shape.js";
import { HeNormal, Zeros } from "../initializers/index.js";
import { Embedding } from "./embedding.js";
import { Layer, layerState, requireInitializer, requireRegularizer, TIED } from "./layer.js";
import { requireBoolean, requireCount } from "./options.js";

// A model input. Passes its value through unchanged.
export class Input extends Layer {
    static typeName = "input";
    static stepwise = true;
    static className = "Input";
    static options = [];
    static inputCount = 1;

    constructor(options = {}) {
        if (options?.shape === undefined) {
            throw new TypeError("An Input layer needs a \"shape\" (without the batch dimension).");
        }
        super(options);
    }

    call([x]) {
        return x;
    }
}

// Turns each sample into one row of values: [batch, a, b, ...] becomes [batch, a * b * ...].
export class Flatten extends Layer {
    static typeName = "flatten";
    static className = "Flatten";
    static options = [];
    static inputCount = 1;

    call([x], ops) {
        if (!isBatch(x.shape[0])) {
            throw new RangeError(`Layer "${this.name}" needs the batch dimension first, but got ${formatShape(x.shape)}.`);
        }
        return ops.reshape(x, [x.shape[0], sizeOf(x.shape.slice(1))]);
    }
}

// The Embedding layer that the option `tiedTo` of the Dense layer `dense` names (the layer itself,
// for a node made by share()), checked: its table has a row per unit, and no option of a kernel of
// the Dense's own is given.
function requireTied(dense, tiedTo, options) {
    if (!(tiedTo instanceof Embedding)) {
        throw new TypeError(`Layer "${dense.name}": "tiedTo" must be an Embedding layer, whose table is this layer's kernel, transposed.`);
    }
    const embedding = layerState(tiedTo).original;
    for (const [option, theirs] of [["kernelInitializer", "embeddingsInitializer"], ["kernelRegularizer", "embeddingsRegularizer"]]) {
        if (options[option] !== undefined && options[option] !== null) {
            throw new TypeError(`Layer "${dense.name}": with "tiedTo", its kernel is the table of layer "${embedding.name}", so it takes no "${option}": that layer has "${theirs}".`);
        }
    }
    if (embedding.inputDim !== dense.units) {
        throw new RangeError(`Layer "${dense.name}": tied to layer "${embedding.name}", it has a unit per row of that layer's table, ${embedding.inputDim} (its "inputDim"), but its "units" are ${dense.units}.`);
    }
    return embedding;
}

// The table of the Embedding layer that `dense` is tied to, for inputs of `inputShape`, inside its
// build(). The model builds that layer first (orderLayers() in model/build/layers.js); one of
// another model, or one not built yet (for a Dense inside a layer that holds it), has no variable
// in this model's graph.
function tiedTable(dense, inputShape) {
    const embedding = dense[TIED];
    const table = layerState(embedding).built ? embedding.embeddings : null;
    if (!table || layerState(dense).building.graph.variables.get(table.name) !== table) {
        throw new Error(`Layer "${dense.name}" is tied to layer "${embedding.name}", which is not a layer of this model, built before it.`);
    }
    if (inputShape.at(-1) !== embedding.outputDim) {
        throw new RangeError(`Layer "${dense.name}": tied to layer "${embedding.name}", it takes that layer's vectors, of ${embedding.outputDim} numbers (its "outputDim"), but got an input of ${formatShape(inputShape)}.`);
    }
    return table;
}

// A fully connected layer: activation(x * kernel + bias), on the last axis of its input:
// [batch, features] gives [batch, units], and [batch, steps, features] gives [batch, steps, units]
// (the same weights for every step). With `tiedTo`, an Embedding layer of the same model, the
// kernel is that layer's table [units, features], transposed: no variable of this layer's, but the
// Embedding's, which the gradients of both uses train (a language model's output layer, as GPT-2
// ties it to its token embedding).
export class Dense extends Layer {
    static typeName = "dense";
    static stepwise = true;
    static className = "Dense";
    static options = ["units", "activation", "tiedTo", "kernelInitializer", "biasInitializer", "useBias", "kernelRegularizer", "biasRegularizer"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - units:             number of outputs
     * - activation:        a registered name or a function (x, ops) => value. Default: none.
     * - tiedTo:            an Embedding layer of the same model, whose table, transposed, is the
     *                      kernel: its inputDim is `units`. Default: none, a kernel of its own.
     * - kernelInitializer: default HeNormal
     * - biasInitializer:   default Zeros
     * - useBias:           default true
     * - kernelRegularizer, biasRegularizer: a term of the weight that training minimises
     *                      (gw.regularizers). Default: none.
     */
    constructor(options = {}) {
        super(options);
        const { units, activation, kernelInitializer = new HeNormal(), biasInitializer = new Zeros(), useBias = true } = options;
        this.units = requireCount(this, "units", units);
        this[TIED] = options.tiedTo === undefined || options.tiedTo === null ? null : requireTied(this, options.tiedTo, options);
        requireInitializer(this, "kernelInitializer", kernelInitializer);
        requireInitializer(this, "biasInitializer", biasInitializer);
        // Resolved here, so that an unknown name fails where the layer is created.
        this.activation = resolveActivation(activation);
        this.kernelInitializer = kernelInitializer;
        this.biasInitializer = biasInitializer;
        this.useBias = requireBoolean(this, "useBias", useBias);
        this.kernelRegularizer = requireRegularizer(this, "kernelRegularizer", options.kernelRegularizer);
        this.biasRegularizer = requireRegularizer(this, "biasRegularizer", options.biasRegularizer);
    }

    build([inputShape]) {
        if (inputShape.length === 0) {
            throw new RangeError(`Layer "${this.name}" needs an input with at least one dimension besides the batch, but got ${formatShape(inputShape)}.`);
        }
        this.table = this[TIED] === null ? null : tiedTable(this, inputShape);
        this.kernel = this.table ? null : this.addVariable("kernel", [inputShape.at(-1), this.units], { "initializer": this.kernelInitializer, "regularizer": this.kernelRegularizer });
        this.bias = this.useBias ? this.addVariable("bias", [this.units], { "initializer": this.biasInitializer, "regularizer": this.biasRegularizer }) : null;
    }

    call([x], ops) {
        // The table transposed: with the product, one op where a backend has matmulTransposed.
        let output = ops.matmul(x, this.table ? ops.transpose(ops.read(this.table)) : ops.read(this.kernel));
        if (this.bias) {
            output = ops.add(output, ops.read(this.bias));
        }
        return this.activation(output, ops);
    }
}
