// Tensor: values with a shape and a dtype. Tensors are immutable.
// For now a tensor lives in host memory only; device copies come with the GPU backends.
//
// Storage: a native dtype is kept in its typed array. A packed dtype (FP4, FP8, int4, ...) is
// kept as tightly packed bytes, so a float4 tensor really takes half a byte per element.

import { castValues, getDType, inferDType, valuesFrom } from "./dtype.js";
import { validateShape, sizeOf, formatShape } from "./graph/shape.js";
import { trackTensor, untrackTensor } from "./memory.js";

// Internal access to a tensor's values as numbers that kernels can calculate with.
// For native dtypes this is the stored array itself, without a copy. Not part of the public API.
export const VALUES = Symbol("gradweaver.tensor.values");

// Marks the internal constructor call made by Tensor.fromBytes().
const FROM_BYTES = Symbol("gradweaver.tensor.fromBytes");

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

function isTypedArray(data) {
    return ArrayBuffer.isView(data) && !(data instanceof DataView);
}

// Turns the stored bytes of a tensor into its storage form.
function storageFromBytes(bytes, dtype, size) {
    if (!(bytes instanceof Uint8Array)) {
        throw new TypeError("Tensor bytes must be a Uint8Array.");
    }
    const expected = dtype.packed ? dtype.packed.byteLength(size) : size * dtype.array.BYTES_PER_ELEMENT;
    if (bytes.length !== expected) {
        throw new RangeError(`${size} elements of ${dtype.name} need ${expected} bytes, but got ${bytes.length}.`);
    }
    // Copied: the tensor must not change with the caller's buffer, and typed arrays need alignment.
    const copy = bytes.slice();
    return dtype.packed ? copy : new dtype.array(copy.buffer);
}

export class Tensor {
    #storage;
    #shape;
    #dtype;
    #record;

    /**
     * @param data    the values: a typed array or a plain array of numbers. A typed array that
     *                already has the dtype's type is not copied, so do not change it afterwards.
     *                For a packed dtype the values are rounded to the nearest ones it can hold.
     * @param shape   dimensions; their product must equal the number of values
     * @param options { dtype }: default is taken from the typed array, "float32" for a plain array
     */
    constructor(data, shape, options = {}) {
        this.#shape = validateShape(shape);
        const size = sizeOf(this.#shape);

        if (options[FROM_BYTES]) {
            const dtype = getDType(options.dtype);
            this.#storage = storageFromBytes(data, dtype, size);
            this.#dtype = dtype;
        } else {
            if (!Array.isArray(data) && !isTypedArray(data)) {
                throw new TypeError("Tensor data must be a typed array or an array of numbers.");
            }
            if (data instanceof BigInt64Array || data instanceof BigUint64Array) {
                throw new TypeError("64-bit integer arrays are not supported; convert the values to another typed array first.");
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
            if (size !== data.length) {
                throw new RangeError(`Shape ${formatShape(this.#shape)} needs ${size} values, but got ${data.length}.`);
            }
            if (dtype.packed) {
                this.#storage = dtype.packed.encode(data);
            } else {
                // A typed array of the right type is used as it is, without a copy.
                this.#storage = data.constructor === dtype.array ? data : valuesFrom(data, dtype.name);
            }
            this.#dtype = dtype;
        }

        this.#record = { "byteLength": this.#storage.byteLength, "released": false };
        trackTensor("host", this.#record.byteLength);
        finalizer.register(this, this.#record, this.#record);
    }

    /**
     * Creates a tensor from its stored bytes, as returned by bytes(): the typed array's bytes
     * for a native dtype, the packed codes for a packed dtype. The bytes are copied.
     */
    static fromBytes(bytes, shape, dtype) {
        return new Tensor(bytes, shape, { dtype, [FROM_BYTES]: true });
    }

    get shape() {
        return this.#shape;
    }

    get dtype() {
        return this.#dtype.name;
    }

    get disposed() {
        return this.#record.released;
    }

    // Resolves to a copy of the values as numbers, converted if a dtype is given.
    // For a packed dtype the numbers come in a Float32Array (floats) or a small integer array.
    async data(dtype) {
        const values = this[VALUES];
        if (dtype !== undefined && getDType(dtype) !== this.#dtype) {
            return castValues(values, dtype);
        }
        // Decoding a packed tensor already made a new array.
        return this.#dtype.packed ? values : values.slice();
    }

    // Resolves to a copy of the stored bytes. This is the compact form, for saving or sending.
    async bytes() {
        const values = this.#live();
        return new Uint8Array(values.buffer, values.byteOffset, values.byteLength).slice();
    }

    // Frees the tensor's memory. Safe to call more than once.
    dispose() {
        if (!this.#record.released) {
            release(this.#record);
            finalizer.unregister(this.#record);
            this.#storage = null;
        }
    }

    [DISPOSE]() {
        this.dispose();
    }

    get [VALUES]() {
        const storage = this.#live();
        return this.#dtype.packed ? this.#dtype.packed.decode(storage, sizeOf(this.#shape)) : storage;
    }

    #live() {
        if (this.#record.released) {
            throw new Error("This tensor has been disposed.");
        }
        return this.#storage;
    }
}
