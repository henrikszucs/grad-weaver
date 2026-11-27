// Tensor: values with a shape and a dtype. Tensors are immutable.
// For now a tensor lives in host memory only; device copies come with the GPU backends.

import { castValues, getDType, inferDType, valuesFrom } from "./dtype.js";
import { validateShape, sizeOf, formatShape } from "./graph/shape.js";
import { trackTensor, untrackTensor } from "./memory.js";

// Internal access to a tensor's values without copying. Not part of the public API.
export const VALUES = Symbol("gradweaver.tensor.values");

// `using` declarations call this method. Older runtimes without the symbol still get dispose().
const DISPOSE = Symbol.dispose ?? Symbol.for("Symbol.dispose");

// Safety net: keeps gw.memory() correct for tensors that are garbage-collected without dispose().
const finalizer = new FinalizationRegistry((record) => release(record));

function release(record) {
    if (!record.released) {
        record.released = true;
        untrackTensor("host", record.byteLength);
    }
}

function toValues(data, dtype) {
    // A typed array of the right type is used as it is, without a copy.
    return data.constructor === dtype.array ? data : valuesFrom(data, dtype.name);
}

export class Tensor {
    #values;
    #shape;
    #dtype;
    #record;

    /**
     * @param data    a typed array or a plain array of numbers. A typed array that already has
     *                the right type is not copied, so do not change it afterwards.
     * @param shape   dimensions; their product must equal the number of values
     * @param options { dtype }: default is taken from the typed array, "float32" for a plain array
     */
    constructor(data, shape, options = {}) {
        if (!Array.isArray(data) && !(ArrayBuffer.isView(data) && !(data instanceof DataView))) {
            throw new TypeError("Tensor data must be a typed array or an array of numbers.");
        }
        let dtype;
        if (options.dtype !== undefined) {
            dtype = getDType(options.dtype);
        } else if (Array.isArray(data)) {
            dtype = getDType("float32");
        } else {
            dtype = inferDType(data);
            if (!dtype) {
                throw new TypeError(`Cannot tell the dtype of a ${data.constructor.name}; pass the "dtype" option.`);
            }
        }

        this.#shape = validateShape(shape);
        if (sizeOf(this.#shape) !== data.length) {
            throw new RangeError(`Shape ${formatShape(this.#shape)} needs ${sizeOf(this.#shape)} values, but got ${data.length}.`);
        }
        this.#values = toValues(data, dtype);
        this.#dtype = dtype.name;

        this.#record = { "byteLength": this.#values.byteLength, "released": false };
        trackTensor("host", this.#record.byteLength);
        finalizer.register(this, this.#record, this.#record);
    }

    get shape() {
        return this.#shape;
    }

    get dtype() {
        return this.#dtype;
    }

    get disposed() {
        return this.#record.released;
    }

    // Resolves to a copy of the values, converted if a dtype is given.
    async data(dtype) {
        const values = this[VALUES];
        return dtype === undefined || dtype === this.#dtype ? values.slice() : castValues(values, dtype);
    }

    // Frees the tensor's memory. Safe to call more than once.
    dispose() {
        if (!this.#record.released) {
            release(this.#record);
            finalizer.unregister(this.#record);
            this.#values = null;
        }
    }

    [DISPOSE]() {
        this.dispose();
    }

    get [VALUES]() {
        if (this.#record.released) {
            throw new Error("This tensor has been disposed.");
        }
        return this.#values;
    }
}
