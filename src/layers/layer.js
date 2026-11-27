// Layer: the base class of all layers. See "Wiring layers" and "Variables and state" in
// docs/plans/core-architecture.md.
//
// A layer is one node in the layer graph. It never calculates anything itself: call() emits
// ops through the op builder, and the model runs them.

import { validateShape } from "../core/graph/shape.js";
import { getDType } from "../core/dtype.js";
import { nextName, typeNameOf } from "../core/naming.js";

// The wiring of a layer node. Kept under a symbol, not in private fields, because share()
// creates a node whose prototype is the original layer, and private fields do not follow
// the prototype chain.
const STATE = Symbol("gradweaver.layer.state");

// For the model: the wiring of a layer node.
export function layerState(layer) {
    return layer[STATE];
}

function setState(layer, state) {
    Object.defineProperty(layer, STATE, { "value": state });
}

export class Layer {
    /**
     * @param options
     * - name:      default: generated from the class name and a counter, e.g. "dense_1"
     * - trainable: false freezes the layer's variables. Default true.
     * - shape:     input shape without the batch dimension; makes this layer a model input
     * - dtype:     dtype of that input. Default "float32".
     */
    constructor(options = {}) {
        const { name, trainable = true, shape, dtype = "float32" } = options;
        if (name !== undefined && (typeof name !== "string" || name === "" || name.includes("/"))) {
            throw new TypeError("A layer name must be a non-empty string without \"/\".");
        }
        setState(this, {
            "name": name ?? nextName(typeNameOf(this)),
            "trainable": Boolean(trainable),
            // Set if this node is a model input.
            "input": shape === undefined ? null : { "shape": validateShape(shape), "dtype": getDType(dtype).name },
            // What feeds this node: [{ layer, index }].
            "sources": [],
            // The layer whose variables this node uses: itself, unless made by share().
            "original": this,
            // Set by the model while build() runs: where addVariable() puts variables.
            "building": null,
            "built": false
        });
    }

    get name() {
        return this[STATE].name;
    }

    get trainable() {
        return this[STATE].original[STATE].trainable;
    }

    // Makes the outputs of `sources` the inputs of this layer, in order. Returns this layer.
    connect(...sources) {
        const state = this[STATE];
        if (state.sources.length > 0) {
            throw new Error(`Layer "${state.name}" is already connected. To use the same weights in two places, use share().`);
        }
        if (state.input) {
            throw new Error(`Layer "${state.name}" has a "shape", which makes it a model input; it cannot also be connected.`);
        }
        if (sources.length === 0) {
            throw new TypeError(`Layer "${state.name}": connect() needs at least one source.`);
        }
        state.sources = sources.map((source) => {
            if (source instanceof Layer) {
                return { "layer": source, "index": 0 };
            }
            if (source && source.layer instanceof Layer && Number.isInteger(source.index) && source.index >= 0) {
                return { "layer": source.layer, "index": source.index };
            }
            throw new TypeError(`Layer "${state.name}": a source must be a layer or layer.output(index).`);
        });
        return this;
    }

    // Refers to one output of a layer that has several.
    output(index) {
        if (!Number.isInteger(index) || index < 0) {
            throw new TypeError("An output index must be a non-negative integer.");
        }
        return Object.freeze({ "layer": this, index });
    }

    /**
     * A new node in the layer graph that uses the same variables as this layer.
     * The new node reads everything else (options, variables) from this layer too, so a layer
     * that is shared should keep its state in ordinary properties, not private fields.
     */
    share(options = {}) {
        const original = this[STATE].original;
        const twin = Object.create(original);
        setState(twin, {
            "name": options.name ?? nextName(typeNameOf(original)),
            "trainable": original[STATE].trainable,
            "input": null,
            "sources": [],
            original,
            "building": null,
            "built": false
        });
        return twin;
    }

    // Custom layers: declare variables here. Called once, when the input shapes are known.
    // `inputShapes` has one shape per input, without the batch dimension.
    build(inputShapes) {}

    // Custom layers: emit the layer's ops and return its output (or an array of outputs).
    // Runs once per graph and per shared node, so it must not store anything on the layer.
    call(inputs, ops, context) {
        throw new Error(`Layer "${this.name}" does not implement call(inputs, ops, context).`);
    }

    // Declares a variable of this layer. Only inside build().
    addVariable(name, shape, options = {}) {
        const original = this[STATE].original;
        const building = original[STATE].building;
        if (!building) {
            throw new Error(`Layer "${original.name}": addVariable() can only be called inside build().`);
        }
        return building.graph.addVariable(`${original.name}/${name}`, shape, {
            "dtype": options.dtype ?? "float32",
            "initializer": options.initializer ?? null,
            // A frozen layer freezes all of its variables.
            "trainable": original[STATE].trainable && (options.trainable ?? true)
        });
    }
}
