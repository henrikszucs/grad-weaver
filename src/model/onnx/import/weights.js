// The variables an ONNX import makes of the file's initializers: each named from its initializer
// (`layer1.0.conv1.weight` -> `layer1.0.conv1/weight`, at the last "."; tf2onnx's
// `model/dense/kernel:0` -> `model.dense/kernel:0`, the "/"s before the last one made "."s), so
// that getWeights() and the `names` of importWeights() find its layer; laid out as the op that
// reads it first wants it (a convolution's kernel transposed to ours), with the initializer's name
// and that permutation kept in `sources` (decision 9 of the model formats plan); trained unless
// `trainable` says otherwise, or the op reads it as state (BatchNormalization's averages). Their
// values are read from the file once the model's variables exist (incoming()).

import { castValues, getDType } from "../../../core/dtype/index.js";

// The scopes of a model's own variables, which an initializer's name may not take.
const OWN = /^(optimizer|loss:|metric:|accumulated|random:)/;

/** The name of the variable of an initializer called `name`. */
export function variableName(name) {
    if (name.includes("/")) {
        const last = name.lastIndexOf("/");
        return `${name.slice(0, last).replaceAll("/", ".")}${name.slice(last)}`;
    }
    const last = name.lastIndexOf(".");
    return last > 0 && last < name.length - 1 ? `${name.slice(0, last)}/${name.slice(last + 1)}` : `${name}/value`;
}

/** The permutation of a tensor of `rank` axes that leaves it as it is. */
export const identity = (rank) => Array.from({ "length": rank }, (_, axis) => axis);

/** Whether a permutation leaves its tensor as it is. */
export const isIdentity = (permutation) => permutation.every((axis, index) => axis === index);

/** `inner` then `outer` as one permutation: transpose(transpose(x, inner), outer). */
export const composed = (inner, outer) => outer.map((axis) => inner[axis]);

/**
 * The variables of the initializers, shared by the passes: read(ops, name, permutation, options)
 * gives the value of initializer `name` laid out by `permutation` (of the file's axes), making its
 * variable the first time, in that layout. `trainable`: true, false, or a function of the
 * initializer's name.
 */
export class ImportedWeights {
    #graph;
    #initializers;
    #trainable;
    #made = new Map();
    #taken = new Set();
    sources = {};

    constructor(graph, initializers, trainable) {
        this.#graph = graph;
        this.#initializers = initializers;
        this.#trainable = trainable;
    }

    // A variable name of `name` not taken yet.
    #nameOf(name) {
        const base = variableName(name);
        let taken = OWN.test(base) ? `onnx.${base}` : base;
        for (let index = 1; this.#taken.has(taken) || this.#graph.variables.has(taken); index++) {
            taken = `${OWN.test(base) ? `onnx.${base}` : base}_${index}`;
        }
        this.#taken.add(taken);
        return taken;
    }

    read(ops, name, permutation, { state = false } = {}) {
        const { tensor } = this.#initializers.get(name);
        let made = this.#made.get(name);
        if (made === undefined) {
            const variable = this.#nameOf(name);
            const dtype = tensor.dtype;
            // A narrow float trains in a float32 master, as the layers' weights do.
            const masterDType = getDType(dtype).kind === "float" && getDType(dtype).bits < 32 ? "float32" : dtype;
            const parameter = !state && getDType(dtype).kind === "float";
            const trainable = parameter && (typeof this.#trainable === "function" ? Boolean(this.#trainable(name)) : this.#trainable);
            // A parameter that `trainable` leaves out is frozen: a model that nests this one may train it.
            made = { variable, permutation, "object": this.#graph.addVariable(variable, permutation.map((axis) => tensor.dims[axis]), { dtype, masterDType, trainable, "frozen": parameter && !trainable }) };
            this.#made.set(name, made);
            this.sources[variable] = { name, permutation };
        }
        const value = ops.read(made.object);
        // Laid out otherwise already: the variable transposed to the layout asked for.
        const rest = permutation.map((axis) => made.permutation.indexOf(axis));
        return isIdentity(rest) ? value : ops.transpose(value, rest);
    }

    /** The variables made: { variable, initializer, permutation }. */
    get made() {
        return [...this.#made].map(([initializer, { variable, permutation }]) => ({ variable, initializer, permutation }));
    }
}

/**
 * The values of a tensor (an array of its dtype, `shape`) transposed by `permutation`: row after
 * row of the result's last axis, each a walk through the values by that axis's stride (a model's
 * kernels are hundreds of millions of values, so nothing is worked out per value).
 */
export function permuted(values, shape, permutation) {
    if (isIdentity(permutation)) {
        return values;
    }
    const strides = shape.map((_, axis) => shape.slice(axis + 1).reduce((product, size) => product * size, 1));
    const target = permutation.map((axis) => shape[axis]);
    const steps = permutation.map((axis) => strides[axis]);
    const result = new values.constructor(values.length);
    const last = target.length - 1;
    const [row, step] = [target[last], steps[last]];
    const index = new Array(last).fill(0);
    let from = 0;
    for (let position = 0; position < values.length; position += row) {
        for (let at = 0, source = from; at < row; at++, source += step) {
            result[position + at] = values[source];
        }
        // The next row: the index before the last axis counted up, the offset moved with it.
        for (let axis = last - 1; axis >= 0; axis--) {
            from += steps[axis];
            if (++index[axis] < target[axis]) {
                break;
            }
            from -= index[axis] * steps[axis];
            index[axis] = 0;
        }
    }
    return result;
}

/**
 * What the runner reads once the variables exist (see readModel() in ../../load.js): incoming(place)
 * reads each variable's initializer from the file, lays it out, and calls place(name, values) in
 * the dtype it is kept in. `valuesOf(name)` resolves to an initializer's values.
 */
export function incomingWeights(made, graph, initializers, valuesOf) {
    const incoming = async (place) => {
        for (const { variable, initializer, permutation } of made) {
            const values = permuted(await valuesOf(initializer), initializers.get(initializer).tensor.dims, permutation);
            await place(variable, castValues(values, graph.getVariable(variable).masterDType));
        }
    };
    return Object.assign(incoming, { "names": new Set(made.map(({ variable }) => variable)), "close": () => {} });
}
