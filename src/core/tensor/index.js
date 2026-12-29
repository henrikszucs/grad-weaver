// Tensor: values with a shape and a dtype. Tensors are immutable.
//
// A tensor lives in host memory (storage.js), or on a GPU resource (device.js): in a buffer of
// its device, which steps on that device take as it is, and whose values data() reads back.

import { castValues, getDType } from "../dtype/index.js";
import { sizeOf, validateShape } from "../graph/shape.js";
import { requireOptions } from "../options.js";
import { trackTensor, untrackTensor } from "../memory.js";
import { copyOnDevice, deviceOf, readBack, requireStorable, upload } from "./device.js";
import { fromBuffer, fromPixels, toBuffer, toPixels } from "./exchange.js";
import { bytesOf, storageFromBytes, storageFromValues, valuesOf } from "./storage.js";

// Internal access to a tensor's values as numbers that kernels can calculate with.
// For native dtypes this is the stored array itself, without a copy. Not part of the public API.
// A tensor on a resource has none: its values are read back with data().
export const VALUES = Symbol("gradweaver.tensor.values");

// Internal: where a tensor on a resource is, { resource, device, buffer }; null on the host.
export const PLACE = Symbol("gradweaver.tensor.place");

// Internal: the bytes a tensor really takes where it is: its storage on the host, its buffer as
// its device allocated it (a texture's whole rows, a narrow dtype held in 32 bits).
export const BYTES = Symbol("gradweaver.tensor.bytes");

// Marks the internal constructor calls made by Tensor.fromBytes(), fromCodes() and onResource().
const FROM_BYTES = Symbol("gradweaver.tensor.fromBytes");
const TAKEN = Symbol("gradweaver.tensor.taken");
const ON_RESOURCE = Symbol("gradweaver.tensor.onResource");

// `using` declarations call this method. Older runtimes without the symbol still get dispose().
const DISPOSE = Symbol.dispose ?? Symbol.for("Symbol.dispose");

// Safety net: keeps gw.memory() correct, and gives a device its memory back, for tensors that
// are garbage-collected without dispose().
const finalizer = new FinalizationRegistry((record) => release(record));

function release(record) {
    if (!record.released) {
        record.released = true;
        untrackTensor(record.resource, record.byteLength);
        // A device frees a buffer once; one that a removed resource freed already is no more.
        record.place?.device.free(record.place.buffer);
    }
}

// Internal: a tensor that takes a buffer of a device as its own ({ resource, device, buffer }),
// which holds `shape` values of `dtype`.
export function onResource(place, shape, dtype) {
    return new Tensor(null, shape, { dtype, [ON_RESOURCE]: Object.freeze({ ...place }) });
}

// Internal: a tensor on the host that takes `bytes`, its stored bytes (as bytes() gives them), as
// they are: a device's read of a dtype's codes (executable/device-run.js), which nothing else holds.
export function fromCodes(bytes, shape, dtype) {
    return new Tensor(bytes, shape, { dtype, [FROM_BYTES]: true, [TAKEN]: true });
}

export class Tensor {
    #storage = null;
    #place = null;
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
        requireOptions(options, ["dtype"], "The options of a Tensor");
        this.#shape = validateShape(shape);
        const size = sizeOf(this.#shape);
        if (options[ON_RESOURCE]) {
            this.#place = options[ON_RESOURCE];
            this.#dtype = getDType(options.dtype);
            // The device counted the buffer's bytes under the resource when it allocated it.
            this.#record = { "resource": this.#place.resource, "byteLength": 0, "place": this.#place, "released": false };
        } else {
            if (options[FROM_BYTES]) {
                this.#dtype = getDType(options.dtype);
                this.#storage = storageFromBytes(data, this.#dtype, size, options[TAKEN] !== true);
            } else {
                const made = storageFromValues(data, size, this.#shape, options);
                this.#storage = made.storage;
                this.#dtype = made.dtype;
            }
            this.#record = { "resource": "host", "byteLength": this.#storage.byteLength, "place": null, "released": false };
        }
        trackTensor(this.#record.resource, this.#record.byteLength);
        finalizer.register(this, this.#record, this.#record);
    }

    /**
     * Creates a tensor from its stored bytes, as returned by bytes(): the typed array's bytes
     * for a native dtype, the packed codes for a packed dtype. The bytes are copied.
     */
    static fromBytes(bytes, shape, dtype) {
        return new Tensor(bytes, shape, { dtype, [FROM_BYTES]: true });
    }

    /**
     * Resolves to a tensor of the pixels of an image, [height, width, channels], or of an array
     * of images of one size, [n, height, width, channels], on the host or on a GPU resource,
     * which converts them there (exchange.js). `options`: { resource, channels, dtype }.
     */
    static fromPixels(source, options) {
        return fromPixels(source, options, MAKE);
    }

    /**
     * Resolves to a tensor on a "webgpu" resource of the values of the application's GPUBuffer of
     * its device, copied there (exchange.js). `options`: { resource, dtype, offset }.
     */
    static fromBuffer(buffer, shape, options) {
        return fromBuffer(buffer, shape, options, MAKE);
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

    // "host", or the id of the GPU resource whose memory holds the values.
    get resource() {
        return this.#record.resource;
    }

    // Resolves to a copy of the values as numbers, converted if a dtype is given; a tensor on a
    // resource reads them back. For a packed dtype the numbers come in a Float32Array, or in a
    // Float64Array if a float32 cannot hold them exactly (integers, and floats with a wide
    // exponent).
    async data(dtype) {
        const place = this.#live().place;
        // Decoding a packed tensor or reading back already made a new array.
        const values = place ? await this.#readBack() : this[VALUES];
        if (dtype !== undefined && getDType(dtype) !== this.#dtype) {
            return castValues(values, dtype);
        }
        return place || this.#dtype.packed ? values : values.slice();
    }

    // Resolves to a copy of the stored bytes. This is the compact form, for saving or sending.
    async bytes() {
        const { place, storage } = this.#live();
        if (place) {
            return bytesOf(await this.#readBack(), this.#dtype);
        }
        return new Uint8Array(storage.buffer, storage.byteOffset, storage.byteLength).slice();
    }

    /**
     * Resolves to a new tensor with the same values on `resource`: "host" (or a CPU resource,
     * whose memory is the host's), or a GPU resource, which must be able to hold the dtype. The
     * tensor itself stays as it is.
     */
    async to(resource) {
        const { place, storage } = this.#live();
        const target = deviceOf(resource);
        const dtype = this.#dtype.name;
        const shape = [...this.#shape];
        if (target === null) {
            if (place) {
                return new Tensor(await this.#readBack(), shape, { dtype });
            }
            return Tensor.fromBytes(new Uint8Array(storage.buffer, storage.byteOffset, storage.byteLength), shape, dtype);
        }
        requireStorable(target, resource, dtype);
        let buffer;
        if (place?.device === target) {
            buffer = await copyOnDevice(place, dtype, sizeOf(shape));
        } else {
            buffer = await upload(target, place ? await this.#readBack() : this[VALUES], dtype);
        }
        return onResource({ resource, "device": target, buffer }, shape, dtype);
    }

    // Draws the tensor, [height, width, channels] or [1, height, width, channels], into a target
    // of that size: on its GPU, where the target is there; else from its values (exchange.js).
    async toPixels(target) {
        return toPixels(this.#exchanged(), target);
    }

    // Copies the tensor, on a "webgpu" resource, into the application's GPUBuffer of its device,
    // from `offset` on (exchange.js).
    async toBuffer(buffer, options) {
        return toBuffer(this.#exchanged(), buffer, options);
    }

    // Frees the tensor's memory, on the host or on its resource. Safe to call more than once.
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
        const { place, storage } = this.#live();
        if (place) {
            throw new Error(`This tensor is on resource "${place.resource}": its values are read with data(), or moved with to("host").`);
        }
        return valuesOf(storage, this.#dtype, sizeOf(this.#shape));
    }

    get [PLACE]() {
        return this.#live().place;
    }

    get [BYTES]() {
        const { place, storage } = this.#live();
        return place ? place.device.allocatedBytes(place.buffer) : storage.byteLength;
    }

    // What exchange.js needs of the tensor: where it is, its shape and dtype, and its values.
    #exchanged() {
        return { "place": this.#live().place, "shape": this.#shape, "dtype": this.#dtype.name, "data": () => this.data() };
    }

    #readBack() {
        return readBack(this.#place, this.#dtype.name, sizeOf(this.#shape));
    }

    #live() {
        if (this.#record.released) {
            throw new Error("This tensor has been disposed.");
        }
        return { "place": this.#place, "storage": this.#storage };
    }
}

// How exchange.js makes tensors: on the host from values, or on a resource from a buffer.
const MAKE = Object.freeze({ "host": (values, shape, dtype) => new Tensor(values, shape, { dtype }), onResource });
