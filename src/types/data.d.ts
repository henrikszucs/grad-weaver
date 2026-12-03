// The `data` namespace: tensors, the samples that a dataset's loader returns, and datasets.

/// <reference lib="esnext.disposable" />

import { DType, DTypeLike, Shape, TypedArray } from "./shared.js";

export namespace data {
    export interface TensorOptions {
        /** Default: taken from the typed array; "float32" for a plain array. */
        dtype?: DTypeLike;
    }

    export class Tensor {
        /**
         * For a packed dtype, the values are rounded to the nearest ones it can hold.
         * A typed array that already has the tensor's dtype is used as it is, without a copy:
         * do not change it afterwards. Everything else is copied (a plain array, a typed
         * array of another type, any data for "bool" or a packed dtype).
         */
        constructor(data: TypedArray | number[], shape: Shape, options?: TensorOptions);
        readonly shape: Shape;
        readonly dtype: DType;
        readonly disposed: boolean;
        /**
         * Where the values are: "host" (JavaScript memory, where the constructor puts them), or
         * the id of a GPU resource ("webgpu", "webgl2", "webgl") whose memory holds them. A
         * tensor on a resource is a model's input there without being uploaded, and `predict()`
         * gives its outputs there when every input is there; `data()` and `bytes()` read it
         * back. When the resource is removed, the tensor's calls reject with a
         * `ResourceLostError`, except `dispose()`.
         */
        readonly resource: string;
        /**
         * Creates a tensor from its stored bytes, as returned by `bytes()`: the typed array's
         * bytes for a native dtype, the packed codes for a packed dtype. The bytes are copied.
         */
        static fromBytes(bytes: Uint8Array, shape: Shape, dtype: DTypeLike): Tensor;
        /**
         * Reads the values back as numbers, optionally converted. For a packed dtype the
         * numbers come in a Float32Array, or in a Float64Array if a float32 cannot hold them
         * exactly (integers, and floats with a wide exponent).
         */
        data(dtype?: DTypeLike): Promise<TypedArray>;
        /** Reads the stored bytes: the compact form, for saving or sending. */
        bytes(): Promise<Uint8Array>;
        /**
         * A new tensor with the same values on a resource: "host", or a resource id. A CPU
         * resource ("js", "wasm") computes in host memory, so a tensor for it is on the host; a
         * GPU resource must be able to hold the dtype (not "float64"), and a "remote" one holds
         * none. This tensor stays as it is.
         */
        to(resource: string): Promise<Tensor>;
        /** Frees host and device memory. Safe to call more than once. */
        dispose(): void;
        [Symbol.dispose](): void;
    }

    /** One sample, without a batch dimension. Use arrays for models with several inputs or outputs. */
    export interface Sample {
        x: Tensor | Tensor[];
        y: Tensor | Tensor[];
    }

    export interface DatasetOptions {
        /** Seed for `shuffle` and `split`: an integer from 0 to 4294967295. Default: 0. */
        seed?: number;
        /**
         * Most memory, in bytes, that loaded samples may occupy, on the host or on the resource
         * that holds them. Default: 0 (nothing is kept).
         */
        cacheMemory?: number;
        /** Samples per batch. Default: 1. */
        batch?: number;
        /**
         * Reorder the definitions before every epoch of training. Default: false. The order
         * follows the seed and the number of epochs the model has trained, so it is new in
         * every epoch, also over several calls of `fit`. Evaluation always uses the same order.
         */
        shuffle?: boolean;
        /** Skip a last batch that is smaller than `batch`. Default: false. */
        dropRemainder?: boolean;
        /** Loader calls that may run at once. Default: 1. */
        concurrency?: number;
    }

    export class Dataset<Definition = any> {
        /**
         * The dataset takes ownership of the tensors a loader returns, and disposes them. A
         * loader may return tensors on a GPU resource (`Tensor.to()`): where every sample's
         * tensor of a batch is on one resource, the batch is stacked there, and a model on that
         * resource alone trains on it without a copy through the host; otherwise the batch is
         * stacked on the host.
         */
        constructor(loader: (definition: Definition) => Promise<Sample>, options?: DatasetOptions);
        /** Number of definitions. */
        readonly size: number;
        add(...definitions: Definition[]): void;
        /**
         * Moves a random share of the definitions into a new dataset and returns it. The new
         * dataset has the same options, so each of the two may cache up to `cacheMemory` bytes.
         */
        split(ratio: number): Dataset<Definition>;
        /** Frees the samples kept by `cacheMemory`. The dataset can still be used afterwards. */
        dispose(): void;
    }
}
