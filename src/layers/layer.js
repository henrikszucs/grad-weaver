// Layer: the base class of all layers. See "Wiring layers" and "Variables and state" in
// docs/plans/2026-11-27-core-architecture.md.
//
// A layer is one node in the layer graph. It never calculates anything itself: call() emits
// ops through the op builder, and the model runs them.

import { getDType } from "../core/dtype/index.js";
import { validateShape } from "../core/graph/shape.js";
import { isBuiltInScope, nameOr, typeNameOf } from "../core/naming.js";
import { Initializer } from "../initializers/index.js";
import { requireClassOptions, requireOptions } from "../core/options.js";
import { Regularizer } from "../regularizers/index.js";
import { notStepwise, requireBoolean } from "./options.js";

// The wiring of a layer node. Kept under a symbol, not in private fields, because share()
// creates a node whose prototype is the original layer, and private fields do not follow
// the prototype chain.
const STATE = Symbol("gradweaver.layer.state");
let connections = 0;   // The layer nodes connected so far (see `connected` below).

/**
 * For the built-in layers whose ops draw random numbers themselves (attentionDropout): the
 * member of a call() context (model/build/forward.js) that takes the next of the layer node's
 * random streams, as context.randomUniform() would, without drawing: it takes { seed } and gives
 * { step, seed, stream }, the inputs and attributes of a randomUniform op.
 */
export const RANDOM_STREAM = Symbol("gradweaver.context.randomStream");

// The member of a layer that uses a variable of another (a Dense with `tiedTo`) that holds that
// layer: the model builds it first (orderLayers() in model/build/layers.js).
export const TIED = Symbol("gradweaver.layer.tied");

// For the model: the wiring of a layer node.
export function layerState(layer) {
    return layer[STATE];
}

function setState(layer, state) {
    Object.defineProperty(layer, STATE, { "value": state });
}

// A layer's name is a scope of the graph, so it may not be one of the model's own (naming.js);
// and it is shown in messages and written into exported files, so it holds no control
// characters (a line end, say).
function requireLayerName(name) {
    if (name !== undefined && (typeof name !== "string" || name === "" || name.includes("/") || /[\u0000-\u001f\u007f-\u009f\u2028\u2029]/.test(name) || isBuiltInScope(name))) {
        throw new TypeError("A layer name must be a non-empty string without \"/\" and without control characters (such as a line end), and not \"optimizer\" or a name that starts with \"loss:\" or \"metric:\", which the model's own parts take.");
    }
}

// What feeds a layer or is a model output: a layer, or layer.output(index).
// Returns { layer, index }, or null if `value` is neither.
export function sourceReference(value) {
    if (value instanceof Layer) {
        return { "layer": value, "index": 0 };
    }
    if (value && value.layer instanceof Layer && Number.isInteger(value.index) && value.index >= 0) {
        return { "layer": value.layer, "index": value.index };
    }
    return null;
}

// For built-in layers: checks an option that must be an initializer, and returns it. `example`
// names one for the message.
export function requireInitializer(layer, option, value, example = "HeNormal") {
    if (!(value instanceof Initializer)) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be an initializer, e.g. new gw.initializers.${example}().`);
    }
    return value;
}

// For built-in layers: checks an option that must be a regularizer, or none (undefined or null), and
// returns it, or null.
export function requireRegularizer(layer, option, value) {
    if (value !== undefined && value !== null && !(value instanceof Regularizer)) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be a regularizer, e.g. new gw.regularizers.L2({ "l2": 0.0001 }).`);
    }
    return value ?? null;
}

export class Layer {
    static className = "Layer";
    static options = ["name", "trainable", "shape", "dtype"];

    /**
     * @param options
     * - name:      default: generated from the class name and a counter, e.g. "dense_1"
     * - trainable: false freezes the layer's variables. Default true.
     * - shape:     input shape without the batch dimension; makes this layer a model input
     * - dtype:     dtype of that input. Default "float32".
     */
    constructor(options = {}) {
        // A built-in layer takes only the options it has (a misspelt one is an error).
        const { name, trainable = true, shape, dtype = "float32" } = requireClassOptions(options, new.target, "Layer options", "layers");
        requireLayerName(name);
        setState(this, {
            "name": nameOr(name, typeNameOf(this)),
            // True if the name was given. A generated name depends on how many layers were
            // created before, so nothing that must be repeatable may be derived from it.
            "named": name !== undefined,
            trainable,
            // Set if this node is a model input.
            "input": shape === undefined ? null : { "shape": validateShape(shape), "dtype": getDType(dtype).name },
            // What feeds this node: [{ layer, index }].
            "sources": [],
            // Set by connect(), growing: orders a shared layer's paths (model/build/updates.js).
            "connected": 0,
            // The layer whose variables this node uses: itself, unless made by share().
            "original": this,
            // Set by the model while build() runs: where addVariable() puts variables and their
            // regularizers, and the name of the random streams its initializers draw from (see
            // buildInner() in inner.js).
            "building": null,
            // True while a model holds this layer's variables: a layer belongs to one model at
            // a time.
            "built": false,
            // The layer that holds this one inside it (TimeDistributed, Bidirectional), while a
            // model holds both: freezing it freezes this one too; and where its variables are
            // then ("<outer>/<path>").
            "wrapper": null,
            "prefix": null
        });
        requireBoolean(this, "trainable", trainable);
    }

    get name() {
        return this[STATE].name;
    }

    get trainable() {
        const state = this[STATE].original[STATE];
        return state.trainable && (state.wrapper?.trainable ?? true);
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
        const references = sources.map((source) => {
            const reference = sourceReference(source);
            if (!reference) {
                throw new TypeError(`Layer "${state.name}": a source must be a layer or layer.output(index).`);
            }
            return reference;
        });
        state.sources = references;
        state.connected = ++connections;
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
        const { name } = requireOptions(options, ["name"], "share() options");
        requireLayerName(name);
        const original = this[STATE].original;
        const twin = Object.create(original);
        // Everything but the name and the wiring is read from the original.
        setState(twin, {
            "name": nameOr(name, typeNameOf(original)),
            "named": name !== undefined,
            "input": null,
            "sources": [],
            "connected": 0,
            original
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

    // True for a layer that treats every step of a sequence alike, on its own (Dense, an
    // activation): its decode() is its call(). A class says so with `static stepwise = true`.
    get stepwise() {
        return this.constructor.stepwise === true;
    }

    /**
     * The decoding pass of a model with `generation` (model/build/decoding.js): one step's outputs
     * from inputs [batch, 1, ...], held ones whole (context.isHeld(), model/build/held.js). A layer
     * neither stepwise nor with a decode() of its own (attention, recurrent layers) cannot generate.
     */
    decode(inputs, ops, context) {
        if (!this.stepwise) {
            throw notStepwise(this, "does not work one step at a time");
        }
        return this.call(inputs, ops, context);
    }

    // Declares a variable of this layer. Only inside build(). A trained one with a `regularizer`
    // adds its term to what training minimises.
    addVariable(name, shape, options = {}) {
        const original = this[STATE].original;
        const building = original[STATE].building;
        if (!building) {
            throw new Error(`Layer "${original.name}": addVariable() can only be called inside build().`);
        }
        const dtype = getDType(options.dtype ?? "float32");
        // A frozen layer freezes all of its variables. Only float variables are trained:
        // a gradient does not exist for integers and booleans.
        const trainable = original.trainable && requireBoolean(original, `trainable" of "${name}`, options.trainable ?? true) && dtype.kind === "float";
        // Master weights: a trained variable in a float narrower than float32 is kept and
        // updated in float32 (float64 for a packed float wider than float32), and every read
        // rounds it to its own dtype. An update smaller than the gap between two values of the
        // narrow dtype would otherwise be lost when it is stored.
        let masterDType = null;
        if (trainable && dtype.name !== "float32" && dtype.name !== "float64") {
            masterDType = dtype.packed ? dtype.widen : "float32";
        }
        const regularizer = requireRegularizer(original, `regularizer" of "${name}`, options.regularizer);
        const variable = building.graph.addVariable(`${building.prefix ?? original.name}/${name}`, shape, {
            "dtype": dtype.name,
            masterDType,
            "initializer": (options.initializer ?? null) === null ? null : requireInitializer(original, `initializer" of "${name}`, options.initializer),
            trainable,
            "seedName": `${building.seedName}/${name}`
        });
        if (regularizer !== null && trainable) {
            building.regularized.push({ variable, regularizer });
        }
        return variable;
    }
}
