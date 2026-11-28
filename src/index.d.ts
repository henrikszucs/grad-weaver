/// <reference lib="esnext.disposable" />
/// <reference lib="esnext.float16" />

/**
 * GradWeaver public API.
 *
 * Conventions that hold everywhere:
 * - Every class is created with `new` and takes one options object.
 * - Anything that touches a device returns a Promise.
 * - Options have defaults wherever a sensible one exists; only what defines the object is required.
 * - Tensors and models hold device memory: free them with `dispose()` or a `using` declaration.
 * - Layers, losses, metrics and activations are all written with the same op builder (`ops.OpBuilder`),
 *   so custom ones run on every backend.
 *
 * The API is one object, the default export: `import gw from "gradweaver"`. Every namespace is
 * a named export as well: `import { layers } from "gradweaver"`. With `require("gradweaver")`,
 * the namespaces are properties of the result.
 */

/** Dimensions of a tensor. In layer options and loader results the batch dimension is left out. */
export type Shape = number[];

/**
 * Name of a data type.
 * - Standard formats: "float16" (needs a runtime with Float16Array), "float32" (the default),
 *   "float64", the 8, 16 and 32-bit integers, and "bool". 64-bit integers are not supported.
 * - Industry formats: "fp4_e2m1", "fp8_e4m3", "fp8_e5m2", "bfloat16".
 * - Any other size is described with `dtypes.Integer`, `dtypes.Float` or `dtypes.Codebook`.
 *   Such a dtype also has a name that states its layout, which can be used directly:
 *   "int5", "uint13", "float6_e3m2", "float16_e5m10_ieee", "float8_e4m3_nan".
 */
export type DType =
    | "float16"
    | "float32"
    | "float64"
    | "int8"
    | "int16"
    | "int32"
    | "uint8"
    | "uint16"
    | "uint32"
    | "bool"
    | "fp4_e2m1"
    | "fp8_e4m3"
    | "fp8_e5m2"
    | "bfloat16"
    | `int${number}`
    | `uint${number}`
    | `float${number}_e${number}m${number}`
    | `float${number}_e${number}m${number}_ieee`
    | `float${number}_e${number}m${number}_nan`
    | (string & {});

/** A dtype is accepted as its name or as a `dtypes` object. */
export type DTypeLike = DType | dtypes.DType;

/** Each typed array implies the dtype of the same name. For "bool", pass the dtype with a Uint8Array. */
export type TypedArray =
    | Float16Array
    | Float32Array
    | Float64Array
    | Int8Array
    | Uint8Array
    | Int16Array
    | Uint16Array
    | Int32Array
    | Uint32Array;

/**
 * Receives a saved model piece by piece, in order. `file` names the file the chunk belongs
 * to ("model.gw" for the native format). Saving waits for a returned Promise.
 */
export type ChunkCallback = (chunk: Uint8Array, file: string) => void | Promise<void>;

/**
 * Where a saved model is read from: its bytes, a stream (such as `fetch(url).body`), or an
 * async iterable of chunks (such as a Node file stream).
 */
export type ModelSource = Uint8Array | ReadableStream<Uint8Array> | AsyncIterable<Uint8Array>;

export namespace backend {
    /**
     * Name of a backend. "js" is the CPU backend and always available. "remote" is a resource
     * of another GradWeaver instance (distributed computing).
     */
    export type BackendName = "js" | "webgpu" | "webgl" | "cuda" | "rocm" | "remote" | (string & {});

    export interface ResourceOptions {
        /** Generated if not provided. */
        id?: string;
        /**
         * Which backend runs the resource. "auto" picks the fastest local backend that is
         * available: "cuda" or "rocm" if installed, then "webgpu", "webgl", "js".
         */
        backend: BackendName | "auto";
        /** GPU index or adapter name. */
        device?: number | string;
        /**
         * Backend-specific settings. For "remote": `{ channel, resource }`. For "webgpu":
         * `{ features }`, the optional WebGPU features to use (default: each one the adapter
         * has, of "shader-f16", which lets float16 and fp8 take 16 bits on the GPU).
         */
        options?: Record<string, unknown>;
    }

    export interface ResourceInfo {
        id: string;
        /** The backend in use; for "auto", the one that was picked. */
        backend: BackendName;
        /** Device features that kernels can require, such as "shader-f16". */
        features: string[];
        /**
         * Data types the device calculates in. A narrower dtype runs on the device too, held in
         * a wider one and rounded back after each op; what no dtype of the device holds exactly
         * (float64 on a GPU) runs on the host.
         */
        dtypes: DType[];
    }

    export interface ChannelOptions {
        /**
         * Sends one message to the other instance. The library waits for a returned Promise
         * before it sends the next message, so a slow connection is not flooded.
         */
        send: (bytes: Uint8Array) => void | Promise<void>;
        /** Called when the library ends the channel, so the application can close its connection. */
        close?: () => void;
        /** Called when the channel has ended, from either side. */
        onClose?: (reason?: string) => void;
        /** Called when the other instance sends something the library cannot use. */
        onError?: (error: Error) => void;
    }

    /**
     * A connection to another GradWeaver instance, independent of the transport. The library
     * does no networking itself: the application opens the connection, tells the channel how
     * to send, and hands it every message that arrives.
     * Messages must arrive complete and in order.
     */
    export class Channel {
        constructor(options: ChannelOptions);
        /** The functions from the options. They can be replaced at any time. */
        send: (bytes: Uint8Array) => void | Promise<void>;
        onClose?: (reason?: string) => void;
        onError?: (error: Error) => void;
        readonly closed: boolean;
        /** The application calls this for every message that arrives. */
        receive(bytes: Uint8Array | ArrayBuffer): void;
        /** The application calls this when the connection ends; it can also end the channel itself. */
        close(reason?: string): void;
    }

    /**
     * What `createChannel` accepts: a browser or Node `WebSocket`, a socket from the "ws"
     * package, or a `Worker` / `MessagePort`.
     */
    export type ChannelSource =
        | { send(data: any): void; addEventListener(type: string, listener: (event: any) => void): void }
        | { send(data: any): void; on(event: string, listener: (...args: any[]) => void): unknown }
        | { postMessage(message: any, transfer?: any[]): void; addEventListener(type: string, listener: (event: any) => void): void };

    /**
     * Shortcut that builds a `Channel` for a common connection type: it sets `send`, forwards
     * incoming messages to `receive`, and closes the channel when the connection ends.
     * The connection may still be opening; messages wait until it is open.
     */
    export function createChannel(source: ChannelSource): Channel;

    /** True if this runtime can use the backend. */
    export function isAvailable(backend: BackendName): Promise<boolean>;

    /** Registers a compute resource and resolves to its id. */
    export function addResource(options: ResourceOptions): Promise<string>;

    /**
     * Frees the device and everything on it. Models that use it can no longer run: their
     * calls reject with `errors.ResourceLostError`, and so does a `fit` that is running, at
     * its next step.
     */
    export function removeResource(id: string): Promise<void>;

    export function listResources(): ResourceInfo[];

    /** Lets the instance at the other end of `channel` use the given local resources. */
    export function offerResources(channel: Channel, options: { resources: string[] }): void;
}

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
        /** Most host memory, in bytes, that loaded samples may occupy. Default: 0 (nothing is kept). */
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
        /** The dataset takes ownership of the tensors a loader returns, and disposes them. */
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

export namespace dtypes {
    /** Base class of the dtype descriptions. Use `Integer`, `Float` or `Codebook`. */
    export class DType {
        protected constructor();
        /** States the whole layout, e.g. "int5" or "float6_e3m2". Graphs and saved models store it. */
        readonly name: string;
        readonly kind: "bool" | "int" | "float";
        /** Bits per element as stored. */
        readonly bits: number;
        readonly signed: boolean;
        toString(): string;
    }

    export interface IntegerOptions {
        /** 1 to 32. */
        bits: number;
        /** Default: true. */
        signed?: boolean;
    }

    /**
     * An integer with 1 to 32 bits. 8, 16 and 32 bits are the native integers, which wrap on
     * overflow; every other width is stored packed and saturates at its limits.
     */
    export class Integer extends DType {
        constructor(options: IntegerOptions);
    }

    export interface FloatOptions {
        /** 1 to 10, or 2 to 11 with `infinity`. */
        exponentBits: number;
        /** 0 or more. With the sign bit and the exponent, at most 32 bits in total. */
        mantissaBits: number;
        /** Reserve the highest exponent for infinity and NaN, as in IEEE 754. Default: false. */
        infinity?: boolean;
        /**
         * There is a NaN. Default: the value of `infinity`. With a NaN but no infinity, a single
         * bit pattern is NaN (as in FP8 E4M3) and the format can have at most 16 bits.
         */
        nan?: boolean;
    }

    /**
     * A float with 1 sign bit, an exponent and a mantissa, laid out as in IEEE 754.
     * Without infinity and NaN every bit pattern is a number, which doubles the range.
     * Numbers are rounded to the nearest value the format can hold, and saturate at its limits.
     */
    export class Float extends DType {
        constructor(options: FloatOptions);
        readonly exponentBits: number;
        readonly mantissaBits: number;
        readonly infinity: boolean;
        readonly nan: boolean;
    }

    export interface CodebookOptions {
        /** The values the dtype can hold: up to 65536 finite numbers. */
        levels: number[];
        /** Bits per element. Default: the fewest that can tell the levels apart. */
        bits?: number;
        /** Default: made from the number of bits and a fingerprint of the levels. */
        name?: string;
    }

    /**
     * A codebook: the dtype holds exactly the listed values, and every number is rounded to
     * the nearest one. This expresses any quantization scheme with fixed values.
     */
    export class Codebook extends DType {
        constructor(options: CodebookOptions);
        readonly levels: readonly number[];
    }

    /** Names of the dtypes in use so far: the built-in ones and those that have been created. */
    export function list(): string[];
}

export namespace ops {
    /** Stands for the batch dimension in a symbolic shape. */
    export const BATCH: unique symbol;

    /** A value in the graph. It has a shape and a dtype, but no data. */
    export interface SymbolicTensor {
        readonly shape: (number | typeof BATCH)[];
        readonly dtype: DType;
    }

    /** A named tensor that persists between steps: a weight or other state. */
    export interface Variable {
        readonly name: string;
        readonly shape: Shape;
        /** The dtype it is used in: what `ops.read` gives in a layer, and what is saved. */
        readonly dtype: DType;
        /**
         * The dtype it is kept and trained in. For master weights (a trained variable of a
         * layer, in a float narrower than float32) "float32", or "float64" for a packed float
         * that float32 cannot hold; otherwise `dtype`.
         */
        readonly masterDType: DType;
        readonly trainable: boolean;
    }

    export interface VariableOptions {
        /** Default: zeros. */
        initializer?: initializers.Initializer;
        /**
         * Default: "float32" in a layer, "float64" in a metric (so that long sums stay
         * accurate). A trained variable of a layer in a narrower float (float16, fp8, a
         * codebook, ...) gets master weights: it is kept and updated in float32, and every
         * read in a layer rounds it to this dtype, so that small updates add up instead of
         * being rounded away. The gradient passes through that rounding unchanged.
         */
        dtype?: DTypeLike;
        /**
         * Default: true. Only float variables are trained: an integer or bool variable is
         * never trainable, and a metric's variables never are.
         */
        trainable?: boolean;
    }

    /** Where an optimizer declares its own state. */
    export interface VariableScope {
        addVariable(name: string, shape: Shape, options?: VariableOptions): Variable;
    }

    /**
     * A plain number becomes a constant. It takes the dtype of the tensor it is combined with
     * if that dtype holds the number exactly, so that `ops.add(bytes, 1)` stays "uint8".
     * Otherwise it is "float32", or "float64" if float32 cannot hold it (`1e39`, `2 ** 24 + 1`),
     * and the result is promoted: `ops.add(bytes, 300)` and `ops.mul(ints, 0.5)` give
     * "float32". Next to a packed float it is always one of those two, never the packed
     * dtype, which would round it (0.01 is 0 in "fp4_e2m1").
     */
    export type Operand = SymbolicTensor | number;

    /**
     * Emits ops into the graph. More ops are added as the op catalog grows.
     *
     * Some ops are composite: defined by the simpler ops they are made of (their decomposition),
     * which is what they compute. A backend runs one with a kernel of its own where it has one
     * (faster, and keeping no values of the decomposition for the backward pass); elsewhere the
     * compiler runs the decomposition instead. Their kernels give the decomposition's results:
     * bit for bit on "js", within float32 precision on a GPU. They are softmax, logSoftmax,
     * sigmoid, variance, normalize and normalizeGrad.
     */
    export interface OpBuilder {
        constant(value: number | number[] | TypedArray, shape?: Shape, dtype?: DTypeLike): SymbolicTensor;
        read(variable: Variable): SymbolicTensor;
        assign(variable: Variable, value: SymbolicTensor): void;
        /** Size of one dimension as a run-time scalar; the way to get the batch size. */
        dim(x: SymbolicTensor, axis: number): SymbolicTensor;
        /** Converts to another dtype. Casting to a narrow dtype quantizes. */
        cast(x: SymbolicTensor, dtype: DTypeLike): SymbolicTensor;
        /**
         * Same elements in the same order. The batch dimension stays a dimension of its own:
         * the dimensions in front of it may be regrouped among themselves, and so may those
         * behind it.
         */
        reshape(x: SymbolicTensor, shape: (number | typeof BATCH)[]): SymbolicTensor;
        transpose(x: SymbolicTensor, axes?: number[]): SymbolicTensor;
        broadcastTo(x: SymbolicTensor, shape: (number | typeof BATCH)[]): SymbolicTensor;
        matmul(a: SymbolicTensor, b: SymbolicTensor): SymbolicTensor;
        add(a: Operand, b: Operand): SymbolicTensor;
        sub(a: Operand, b: Operand): SymbolicTensor;
        mul(a: Operand, b: Operand): SymbolicTensor;
        div(a: Operand, b: Operand): SymbolicTensor;
        neg(x: SymbolicTensor): SymbolicTensor;
        abs(x: SymbolicTensor): SymbolicTensor;
        sqrt(x: SymbolicTensor): SymbolicTensor;
        exp(x: SymbolicTensor): SymbolicTensor;
        log(x: SymbolicTensor): SymbolicTensor;
        relu(x: SymbolicTensor): SymbolicTensor;
        greater(a: Operand, b: Operand): SymbolicTensor;
        select(condition: SymbolicTensor, a: Operand, b: Operand): SymbolicTensor;
        reduceSum(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        reduceMean(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /**
         * The largest element, as `Math.max` finds it: NaN if there is one, and +0 rather than
         * -0. The dtype stays (for bools it is "or"). The largest of nothing (an axis of size 0)
         * is -Infinity, an integer dtype's smallest number, or false. The gradient goes to the
         * largest elements; elements that tie share it.
         */
        reduceMax(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /** Passes the value through and blocks the gradient. */
        stopGradient(x: SymbolicTensor): SymbolicTensor;
        /**
         * A 2-D convolution of images [batch, height, width, channels] (channels last) with a
         * kernel [height, width, input channels, output channels]. `strides` is [down, across],
         * default [1, 1]. `padding`: "valid" (the default: the kernel stays inside the image,
         * which shrinks) or "same" (zeros around the image, so that with strides of 1 the result
         * keeps its size; an odd total padding puts the extra zero after the image, as in
         * TensorFlow).
         */
        conv2d(x: SymbolicTensor, kernel: SymbolicTensor, strides?: [number, number], padding?: "valid" | "same"): SymbolicTensor;
        /**
         * The transpose of conv2d, which spreads each element back over the positions the kernel
         * covered: conv2d's gradient with respect to its input, and the op that makes images
         * larger in decoders. `size` is the [height, width] of the result; convolving the result
         * with the same settings gives the shape of `x`.
         */
        conv2dTranspose(x: SymbolicTensor, kernel: SymbolicTensor, size: [number, number], strides?: [number, number], padding?: "valid" | "same"): SymbolicTensor;
        /**
         * conv2d's gradient with respect to a kernel of `size` [height, width]: each kernel
         * element is the sum, over the batch and every position, of the image element it
         * multiplied times `gradient` there.
         */
        conv2dKernelGradient(x: SymbolicTensor, gradient: SymbolicTensor, size: [number, number], strides?: [number, number], padding?: "valid" | "same"): SymbolicTensor;
        /**
         * Rows of `x` picked by integer indices: x is [rows, ...row], without the batch
         * dimension (a table, such as the vectors of an Embedding), and the result is
         * [...indices, ...row]. An index that names no row (negative, or not below the number of
         * rows) gives zeros: a GPU cannot report it, so no backend does. The gradient with
         * respect to x is scatterAdd.
         */
        gather(x: SymbolicTensor, indices: SymbolicTensor): SymbolicTensor;
        /**
         * A tensor of `rows` rows, each the sum of the rows of `values` whose index names it:
         * values is [...indices, ...row] and the result [rows, ...row]. An index that names no
         * row adds nothing. The gradient of gather, and the other way around.
         */
        scatterAdd(indices: SymbolicTensor, values: SymbolicTensor, rows: number): SymbolicTensor;
        /**
         * Joins tensors of one dtype along an axis. They must agree on every other dimension;
         * the batch dimension cannot be joined.
         */
        concat(values: SymbolicTensor[], axis: number): SymbolicTensor;
        /** `size` elements of an axis, from `start` on. Not along the batch dimension. */
        slice(x: SymbolicTensor, axis: number, start: number, size: number): SymbolicTensor;
        /**
         * Numbers uniform in [0, 1) as float32, of `shape` (which may hold BATCH): multiples of
         * 2^-24 from the counter-based generator Philox4x32-10. They are a pure function of the
         * seed (default 0), the stream (a name, default ""), the step and their position, so
         * every backend draws the same numbers. `step` is a uint32 scalar. A layer draws with
         * `context.randomUniform()`, which supplies the step and a stream of its own.
         */
        randomUniform(step: SymbolicTensor, shape: (number | typeof BATCH)[], seed?: number, stream?: string): SymbolicTensor;
        /**
         * Probabilities along an axis (default: the last), which add up to 1: exp(x) divided by
         * the sum of exp(x). Composite; it subtracts the largest value first, so exp() cannot
         * overflow.
         */
        softmax(x: SymbolicTensor, axis?: number): SymbolicTensor;
        /** The log of softmax, calculated without taking the log of 0. Composite. */
        logSoftmax(x: SymbolicTensor, axis?: number): SymbolicTensor;
        /** 1 / (1 + exp(-x)), written so that it cannot overflow. Composite. */
        sigmoid(x: SymbolicTensor): SymbolicTensor;
        /**
         * The mean of the squared distances from the mean over some axes (default: all):
         * calculated in two passes, which stays accurate. Composite.
         */
        variance(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /**
         * (x - mean) / sqrt(variance + epsilon), the statistics over `axes` (each group of the
         * other axes gets its own), then times `scale` plus `offset`, which broadcast to x. The
         * work of batch and layer normalization. x, scale and offset are float16, float32 or
         * float64, all of one dtype. `epsilon` defaults to 0.001. Composite; its gradient
         * keeps nothing of the size of x but x itself.
         */
        normalize(x: SymbolicTensor, scale: SymbolicTensor, offset: SymbolicTensor, axes: number[], epsilon?: number): SymbolicTensor;
        /**
         * The gradient of normalize with respect to x, given the gradient of its result and the
         * mean and variance of x over `axes` (broadcast to x). Composite.
         */
        normalizeGrad(x: SymbolicTensor, scale: SymbolicTensor, gradient: SymbolicTensor, mean: SymbolicTensor, variance: SymbolicTensor, axes: number[], epsilon?: number): SymbolicTensor;
        /**
         * Symmetric quantization: the integer codes of x, x / scale rounded to the nearest
         * integer (halfway cases to the even one) and saturated to `dtype`, an integer dtype
         * ("int8", "int4", ...). NaN gives 0. x and the scale are floats; the scale broadcasts
         * to x: one for all, or one per channel. The quotient is calculated as the dtype the
         * two promote to is (float32 for packed floats). No gradient flows through codes.
         */
        quantize(x: SymbolicTensor, scale: SymbolicTensor, dtype: DTypeLike): SymbolicTensor;
        /** codes times scale, in the scale's dtype: the values that the codes stand for. Composite. */
        dequantize(codes: SymbolicTensor, scale: SymbolicTensor): SymbolicTensor;
        /**
         * The product of two quantized matrices, a [rows, inner] and b [inner, columns] of
         * integer codes: their products added up as int32 (exact, wrapping as int32 does), then
         * times aScale (one per row, [rows, 1], or one for all) and bScale (one per column, or
         * one for all), which are floats of one dtype, the result's. Composite.
         */
        quantizedMatmul(a: SymbolicTensor, aScale: SymbolicTensor, b: SymbolicTensor, bScale: SymbolicTensor): SymbolicTensor;
    }
}

export namespace activations {
    export type ActivationFunction = (x: ops.SymbolicTensor, ops: ops.OpBuilder) => ops.SymbolicTensor;

    /**
     * A registered name, or a function. Built in: "linear" (the default of a layer), "relu",
     * "sigmoid", and "softmax" (along the last axis).
     */
    export type Activation = string | ActivationFunction;

    /** Registers an activation under a name. */
    export function define(name: string, activation: ActivationFunction): void;
}

export namespace initializers {
    export interface InitializerOptions {
        /**
         * An integer from 0 to 4294967295. Default: 0. Each variable draws from its own stream
         * of the seed, so runs are repeatable and variables get unrelated numbers. The stream
         * is named after the variable: by the name of its layer if the layer was given one,
         * by the position of the layer in the model otherwise. The same model with the same
         * seeds therefore starts with the same weights, however many layers were created
         * before it.
         */
        seed?: number;
    }

    /** A seeded stream of random numbers; the same seed and variable give the same numbers. */
    export interface Random {
        /** An unsigned 32-bit integer. */
        uint32(): number;
        /** Uniform in the open interval (0, 1). */
        uniform(): number;
        /** Normally distributed with mean 0 and standard deviation 1. */
        normal(): number;
        /** An integer from 0 up to, but not including, `limit`. */
        below(limit: number): number;
        /** Shuffles an array in place and returns it. */
        shuffle<T>(items: T[]): T[];
    }

    export class Initializer {
        constructor(options?: InitializerOptions);
        readonly seed: number;
        /**
         * Custom initializers: return the starting values of a variable with this shape, one
         * number per element. Use `random`, not `Math.random()`, so that runs are repeatable.
         */
        protected initialize(shape: Shape, random: Random): ArrayLike<number>;
    }

    export class Zeros extends Initializer {}
    export class Ones extends Initializer {}
    export class HeNormal extends Initializer {}

    export interface RandomUniformOptions extends InitializerOptions {
        /** Default -0.05. */
        min?: number;
        /** Default 0.05. */
        max?: number;
    }

    /** Uniform between `min` and `max`: what an Embedding starts with. */
    export class RandomUniform extends Initializer {
        constructor(options?: RandomUniformOptions);
    }
}

export namespace layers {
    export interface LayerOptions {
        /**
         * Default: generated from the type and a counter, e.g. "dense_1". For a custom class
         * the type is its `static typeName`, or else its class name with a small first letter.
         */
        name?: string;
        /** `false` freezes the layer's variables. Default: true. */
        trainable?: boolean;
        /** Input shape without the batch dimension. Makes this layer a model input. */
        shape?: Shape;
        /** Dtype of the input, used together with `shape`. Default: "float32". */
        dtype?: DTypeLike;
    }

    /** One output of a layer that has several. */
    export interface LayerOutput {
        readonly layer: Layer;
        readonly index: number;
    }

    export type Source = Layer | LayerOutput;

    export interface CallContext {
        /** True while the training graph is built, false for the inference graph. */
        readonly training: boolean;
        /**
         * Adds a term to the training loss, e.g. a weight regularizer. The term is minimised,
         * but it is not part of the losses that `fit` and `evaluate` report: those are the
         * model's `losses`, one per output.
         */
        addLoss(value: ops.SymbolicTensor): void;
        /**
         * Random numbers uniform in [0, 1), float32, of `shape` (which may hold ops.BATCH), new
         * in every training step: the model feeds the number of steps it has trained, so a model
         * resumed from a checkpoint draws what it would have drawn. Each call draws from a
         * stream of its own, named after the layer (its name if it was given one, its position
         * in the model otherwise) and the order of the calls. The same seed (default 0) gives
         * the same numbers on every backend. `evaluate()` and `predict()` draw the numbers of
         * the next training step.
         */
        randomUniform(shape: (number | typeof ops.BATCH)[], options?: { seed?: number }): ops.SymbolicTensor;
    }

    /**
     * A layer object belongs to one model at a time: its variables live in that model. It
     * can be used for another model once the first one is disposed.
     */
    export class Layer {
        constructor(options?: LayerOptions);
        readonly name: string;
        readonly trainable: boolean;
        /** Makes the outputs of `sources` the inputs of this layer, in order. Returns this layer. */
        connect(...sources: Source[]): this;
        /** Refers to one output of a layer with several outputs. */
        output(index: number): LayerOutput;
        /** A new node in the graph that uses the same variables as this layer. */
        share(options?: { name?: string }): this;

        /** Custom layers: declare variables here. Called once, when the input shapes are known. */
        protected build(inputShapes: Shape[]): void;
        /** Custom layers: emit the layer's ops. Must not store anything on the layer. */
        protected call(
            inputs: ops.SymbolicTensor[],
            ops: ops.OpBuilder,
            context: CallContext
        ): ops.SymbolicTensor | ops.SymbolicTensor[];
        protected addVariable(name: string, shape: Shape, options?: ops.VariableOptions): ops.Variable;
    }

    export interface InputOptions extends LayerOptions {
        shape: Shape;
    }

    /** A model input. */
    export class Input extends Layer {
        constructor(options: InputOptions);
    }

    export class Flatten extends Layer {}

    export interface DenseOptions extends LayerOptions {
        units: number;
        /** Default: none (linear). */
        activation?: activations.Activation;
        /** Default: HeNormal. */
        kernelInitializer?: initializers.Initializer;
        /** Default: Zeros. */
        biasInitializer?: initializers.Initializer;
        /** Default: true. */
        useBias?: boolean;
    }

    export class Dense extends Layer {
        constructor(options: DenseOptions);
    }

    export interface Conv2DOptions extends LayerOptions {
        /** The number of kernels, which is the number of channels of the result. */
        filters: number;
        /** A number for both axes, or [height, width]. */
        kernelSize: number | [number, number];
        /** Default 1; a number, or [down, across]. */
        strides?: number | [number, number];
        /**
         * "valid" (the default: the kernel stays inside the image, which shrinks) or "same"
         * (zeros around the image keep its size).
         */
        padding?: "valid" | "same";
        /** Default: none (linear). */
        activation?: activations.Activation;
        /** Default: HeNormal. */
        kernelInitializer?: initializers.Initializer;
        /** Default: Zeros. */
        biasInitializer?: initializers.Initializer;
        /** Default: true. */
        useBias?: boolean;
    }

    /**
     * A 2-D convolution over images [batch, height, width, channels] (channels last): each of
     * `filters` kernels looks at every channel of the pixels it covers, and gives one channel of
     * the result. Its kernel is [height, width, input channels, filters].
     */
    export class Conv2D extends Layer {
        constructor(options: Conv2DOptions);
    }

    export interface Pooling2DOptions extends LayerOptions {
        /**
         * The window, a number or [height, width]. Default 2. It moves by its own size, so that
         * windows do not overlap; the image's height and width must be multiples of it.
         */
        poolSize?: number | [number, number];
    }

    /** The largest value of each window and channel; values that tie share the gradient. */
    export class MaxPooling2D extends Layer {
        constructor(options?: Pooling2DOptions);
    }

    /** The mean of each window and channel. */
    export class AveragePooling2D extends Layer {
        constructor(options?: Pooling2DOptions);
    }

    /** The mean of each channel over the whole image: [batch, height, width, channels] becomes [batch, channels]. */
    export class GlobalAveragePooling2D extends Layer {}

    /** The largest value of each channel over the whole image: [batch, channels]. */
    export class GlobalMaxPooling2D extends Layer {}

    export interface DropoutOptions extends LayerOptions {
        /** The share of values set to zero while the model trains, from 0 up to, but not including, 1. */
        rate: number;
        /** Default 0. */
        seed?: number;
    }

    /**
     * While the model trains, sets a share of its input (`rate`) to zero and scales the rest up
     * by 1 / (1 - rate), so that sums keep their expected size; otherwise it passes its input
     * through. Which values it drops follows the seed, the layer, the training step and the
     * position of each value: the same on every backend, and again after a checkpoint is
     * resumed.
     */
    export class Dropout extends Layer {
        constructor(options: DropoutOptions);
    }

    export interface BatchNormalizationOptions extends LayerOptions {
        /** The axis of the features, counting the batch dimension as axis 0. Default -1. */
        axis?: number;
        /** How much of the running averages each training step keeps. Default 0.99. */
        momentum?: number;
        /** Added to the variance, so that a feature that does not vary is not divided by zero. Default 0.001. */
        epsilon?: number;
        /** Shift by a trained beta. Default true. */
        center?: boolean;
        /** Scale by a trained gamma. Default true. */
        scale?: boolean;
    }

    /**
     * Normalizes each feature (an axis, by default the last: the channels of an image) to mean 0
     * and variance 1, then scales and shifts it by trained amounts. While the model trains, the
     * mean and variance are those of the batch, and running averages of them are kept, which
     * are saved with the weights. Otherwise the averages are used, so that the result for a
     * sample does not depend on the rest of its batch.
     */
    export class BatchNormalization extends Layer {
        constructor(options?: BatchNormalizationOptions);
    }

    export interface LayerNormalizationOptions extends LayerOptions {
        /**
         * The axis or axes to normalize over, counting the batch dimension as axis 0. Default
         * -1. The trained scale and shift have one value per element of those axes.
         */
        axis?: number | number[];
        /** Added to the variance. Default 0.001. */
        epsilon?: number;
        /** Shift by a trained beta. Default true. */
        center?: boolean;
        /** Scale by a trained gamma. Default true. */
        scale?: boolean;
    }

    /**
     * Normalizes each sample over its features to mean 0 and variance 1, then scales and shifts
     * each feature by trained amounts. It does not depend on the rest of the batch, so it trains
     * and predicts alike.
     */
    export class LayerNormalization extends Layer {
        constructor(options?: LayerNormalizationOptions);
    }

    export interface EmbeddingOptions extends LayerOptions {
        /** The number of rows: indices go from 0 to inputDim - 1. */
        inputDim: number;
        /** The length of each vector. */
        outputDim: number;
        /** Default: RandomUniform (from -0.05 to 0.05). */
        embeddingsInitializer?: initializers.Initializer;
    }

    /**
     * Turns integer indices into trained vectors: index i gives row i of a table of `inputDim`
     * rows of `outputDim` numbers. An input [batch, ...] gives [batch, ..., outputDim]. Float
     * inputs are converted to int32 first; an index outside 0 to inputDim - 1 gives zeros.
     */
    export class Embedding extends Layer {
        constructor(options: EmbeddingOptions);
    }

    export interface ConcatenateOptions extends LayerOptions {
        /** Counting the batch dimension as axis 0, which cannot be joined. Default -1. */
        axis?: number;
    }

    /**
     * Joins its inputs (two or more) along an axis. They must agree on every other dimension;
     * inputs of different dtypes are converted to one that holds them all.
     */
    export class Concatenate extends Layer {
        constructor(options?: ConcatenateOptions);
    }
}

export namespace losses {
    export interface LossOptions {
        name?: string;
    }

    export class Loss {
        constructor(options?: LossOptions);
        readonly name: string;
        /** Custom losses: return one value per sample. */
        protected call(
            yTrue: ops.SymbolicTensor,
            yPred: ops.SymbolicTensor,
            ops: ops.OpBuilder
        ): ops.SymbolicTensor;
    }

    export class MeanSquaredError extends Loss {}

    /**
     * Cross-entropy for picking one class out of several. The output gives a score per class
     * along its last axis, with no activation (softmax is part of the loss). The targets are the
     * true class one-hot, or probabilities that add up to 1. An output with more axes than
     * [batch, classes] gives the mean over its positions.
     */
    export class SoftmaxCrossEntropy extends Loss {}

    /**
     * Cross-entropy for yes-or-no answers. Each output value is a score, with no activation:
     * above 0 means yes (the sigmoid is part of the loss). The targets are 1 or 0, or
     * probabilities. Several values per sample give their mean.
     */
    export class BinaryCrossEntropy extends Loss {}
}

export namespace metrics {
    export interface MetricOptions {
        name?: string;
        /** Index of the model output this metric measures. Default: 0. */
        output?: number;
    }

    export class Metric {
        constructor(options?: MetricOptions);
        readonly name: string;
        /** Index of the model output this metric measures. */
        readonly output: number;
        /** Custom metrics: declare accumulator variables here. */
        protected build(): void;
        /** Custom metrics: add one batch to the accumulators. */
        protected update(yTrue: ops.SymbolicTensor, yPred: ops.SymbolicTensor, ops: ops.OpBuilder): void;
        /** Custom metrics: compute the value from the accumulators. */
        protected result(ops: ops.OpBuilder): ops.SymbolicTensor;
        protected addVariable(name: string, shape: Shape, options?: ops.VariableOptions): ops.Variable;
    }

    export class PSNR extends Metric {
        constructor(options?: MetricOptions & { maxValue?: number });
    }

    /**
     * The share of samples whose highest score is the true class's: the class with the largest
     * target. A tie for the highest score counts as right if the true class is among them. With
     * more axes than [batch, classes], every position counts.
     */
    export class CategoricalAccuracy extends Metric {}

    /**
     * The share of yes-or-no answers that are right, over every value of the output: a score
     * above `threshold` means yes, and so does a target above 0.5.
     */
    export class BinaryAccuracy extends Metric {
        /**
         * threshold: default 0, which suits scores (it is a probability of 0.5); use 0.5 for an
         * output that gives probabilities.
         */
        constructor(options?: MetricOptions & { threshold?: number });
        readonly threshold: number;
    }

    /** The mean of |prediction - target| over every value of the epoch. */
    export class MeanAbsoluteError extends Metric {}
}

export namespace optimizers {
    export interface OptimizerOptions {
        /** A number, or a function of the step number. Default: 0.001. */
        learningRate?: number | ((step: number) => number);
        /** Scale gradients down when their global norm exceeds this. Default: off. */
        clipNorm?: number;
    }

    /** One trained variable and the gradient of the loss with respect to it. */
    export interface Update {
        variable: ops.Variable;
        /** Has the variable's shape and its `masterDType` (float32 for master weights). */
        gradient: ops.SymbolicTensor;
    }

    export class Optimizer {
        constructor(options?: OptimizerOptions);
        readonly learningRate: number | ((step: number) => number);
        readonly clipNorm?: number;
        /** The learning rate for a step (0 for the first one). */
        learningRateAt(step: number): number;
        /** Scales the gradients down together if their global norm exceeds `clipNorm`. */
        protected clip(ops: ops.OpBuilder, gradients: ops.SymbolicTensor[]): ops.SymbolicTensor[];
        /**
         * Custom optimizers: emit the ops of one update, with an `ops.assign` for every
         * variable in `updates` and for the optimizer's own state, which is declared with
         * `scope.addVariable`. `learningRate` is a "float64" scalar of the graph. Here
         * `ops.read(variable)` gives what is kept, the master of a variable with master
         * weights, and the assigned value must have that dtype (`variable.masterDType`).
         */
        protected apply(
            scope: ops.VariableScope,
            ops: ops.OpBuilder,
            updates: Update[],
            learningRate: ops.SymbolicTensor
        ): void;
    }

    export interface AdamOptions extends OptimizerOptions {
        /** Default: 0.9. */
        beta1?: number;
        /** Default: 0.999. */
        beta2?: number;
        /** Default: 1e-7. */
        epsilon?: number;
    }

    export class Adam extends Optimizer {
        constructor(options?: AdamOptions);
    }
}

export namespace model {
    export interface CompileOptions {
        /** Force a kernel for an op, by kernel name. For debugging. */
        kernels?: Record<string, string>;
        /** `false` turns element-wise fusion off. Results are the same; for debugging. Default: true. */
        fusion?: boolean;
        /**
         * `false` turns the rewrite rules off: patterns that a backend runs as one op, such as a
         * Dense or Conv2D layer's product, bias and activation. Results are the same (bit for bit
         * on "js"); for debugging and comparison. Default: true.
         */
        rewrites?: boolean;
        /**
         * What to do when the backend has no kernel at all for an op (after composite ops are
         * lowered): "error" (the default) makes `model.create` reject with a CompileError that
         * names the ops; "resource:<id>" runs them on that resource instead, which must be a "js"
         * resource for now (a GPU backend then runs them on the CPU). Work that a GPU backend
         * puts on the CPU by design (float64, dtypes it cannot calculate exactly, small work)
         * needs no fallback.
         */
        fallback?: "error" | `resource:${string}`;
        /** Default float dtype of the model. Default: "float32". */
        precision?: DTypeLike;
    }

    export interface TrainingOptions {
        /** `losses[i]` compares `outputs[i]` with `y[i]`. */
        losses: losses.Loss[];
        /** Default: none. */
        metrics?: metrics.Metric[];
        /** One weight per loss. Default: 1 for each. */
        lossWeights?: number[];
        optimizer: optimizers.Optimizer;
    }

    export interface ModelOptions extends TrainingOptions {
        inputs: layers.Layer[];
        outputs: layers.Source[];
        /** Resource ids; the first is the primary. Default: a "js" resource, added if needed. */
        resources?: string[];
        compile?: CompileOptions;
    }

    /**
     * `losses`, `lossWeights`, `metrics` and `optimizer` replace the saved ones; new loss
     * weights default to 1. A model whose optimizer could not be saved (a class of your own,
     * or a learning rate given as a function) needs `optimizer` to train; without it, it
     * predicts and evaluates.
     */
    export interface LoadOptions extends Partial<TrainingOptions> {
        resources?: string[];
        compile?: CompileOptions;
    }

    export interface Logs {
        losses: { train: number[]; val: number[] };
        metrics: { train: number[]; val: number[] };
    }

    export interface WeightsOptions {
        /**
         * Which weights the model calculates with. "declared" (the default): each variable in
         * its own dtype, as every forward pass uses it and as it is saved; for a variable with
         * master weights, the master rounded to that dtype. "master": the masters themselves
         * (`ops.Variable.masterDType`), unrounded. A model without master weights gives the
         * same results either way.
         */
        weights?: "declared" | "master";
    }

    export interface EvaluationLogs {
        losses: number[];
        metrics: number[];
    }

    export interface FitOptions {
        epochs: number;
        validationData?: data.Dataset;
        /**
         * Stops training before the next step. `fit` then resolves with the epochs finished
         * so far: an epoch counts if all of its steps have run, including those of
         * `validationData`. A signal that is aborted already trains nothing.
         */
        signal?: AbortSignal;
        /**
         * `fit` waits for a callback that returns a Promise. Calls on the model are queued,
         * except while `fit` waits for a callback: then they run at once, so a callback can
         * `evaluate`, `predict` or `dispose` (which stops the training like the signal).
         *
         * `onBatchEnd` gets the losses of that batch, and the metrics of the epoch so far.
         */
        callbacks?: {
            onEpochEnd?: (epoch: number, logs: Logs) => void | Promise<void>;
            onBatchEnd?: (batch: number, logs: EvaluationLogs) => void | Promise<void>;
        };
    }

    export interface ExportOptions {
        /**
         * Default: "gradweaver", one file "model.gw". "pytorch" is to write a Python module
         * and a safetensors file (not implemented yet).
         */
        format?: "gradweaver" | "pytorch";
        /**
         * Make a checkpoint, from which training resumes exactly: also save the optimizer's
         * state and settings, the float32 masters of narrow weights, and the training
         * counters. Default: false.
         */
        optimizer?: boolean;
        /**
         * Save the matrices and kernels (trained weights of two dimensions or more, in float16,
         * float32 or float64) as integer codes with one scale per channel of the last axis
         * (symmetric, see `ops.quantize`): a file about 4 ("int8") or 8 ("int4") times
         * smaller, whose model calculates with the values the codes stand for, and trains only
         * its other weights. Biases, normalization parameters and narrow weights are saved as
         * they are. Not with `optimizer: true`. Default: none.
         */
        quantize?: "int8" | "int4";
    }

    export interface PlanNode {
        op: string;
        layer: string;
        kernel: string;
        /** The dtype the result is stored in. */
        dtype: DType;
        /**
         * The dtype the kernel calculates in. If it differs from `dtype`, the narrow dtype
         * only saves storage for this op on this device; if it is the same, the op runs in it natively.
         */
        computeDType: DType;
        layout: string;
    }

    export interface Plan {
        nodes: PlanNode[];
        /** Planned peak device memory, in bytes. */
        peakMemory: number;
    }

    /**
     * What a code of a `Diagnostic` means:
     * - "dtype-widened": `dtype` is calculated in the wider `computeDType` (and stored as
     *   `storageDType`, where the device says) and each result is brought back to `dtype`:
     *   the results are `dtype`'s, the speed is `computeDType`'s.
     * - "dtype-on-host": the device cannot hold `dtype` (float64 on a GPU), so the work on it
     *   runs on the host, and values move between the device and the host.
     * - "op-on-host": the device has no kernel for `ops` on `dtype` (on a GPU: their exact
     *   result could need more than 32 bits on the way), so they run on the host.
     * - "master-weights" (an info): `variables` of `dtype` are kept and trained in
     *   `masterDType`, and every forward pass uses them rounded to `dtype`.
     * - "kernel-missing", "kernel-not-found", "kernel-not-usable", "kernel-not-applicable": the
     *   errors of kernel selection and of the compile option `kernels`.
     */
    export type DiagnosticCode =
        | "dtype-widened" | "dtype-on-host" | "op-on-host" | "master-weights"
        | "kernel-missing" | "kernel-not-found" | "kernel-not-usable" | "kernel-not-applicable"
        | (string & {});

    /** Something the compiler has to tell about a model on a resource. */
    export interface Diagnostic {
        /**
         * "error": the model cannot run there. "warning": it runs, but not as its dtypes
         * suggest. "info": the same, caused only by built-in parts (losses, metrics and the
         * optimizer keep small sums in float64), or a choice that needs no action (master
         * weights).
         */
        level: "error" | "warning" | "info";
        /** Stable, for code that filters; see `DiagnosticCode`. */
        code: DiagnosticCode;
        /** One sentence for people. */
        message: string;
        resource: string;
        /** The dtype it is about. */
        dtype?: DType;
        /** "dtype-widened": the dtype it is calculated in. */
        computeDType?: DType;
        /** "dtype-widened": the dtype the device stores it in, where the device says. */
        storageDType?: DType;
        /** "master-weights": the dtype the variables are kept and trained in. */
        masterDType?: DType;
        /** "master-weights": the variables. */
        variables?: string[];
        /** The ops concerned. */
        ops: string[];
        /** Where they come from: layer names, "loss:<name>", "metric:<name>", "optimizer". */
        layers: string[];
    }

    export class Model {
        /** Use `model.create` or `model.load`. */
        private constructor();
        /** Resolves to one `Logs` entry per finished epoch. */
        fit(dataset: data.Dataset, options: FitOptions): Promise<Logs[]>;
        /**
         * Measures the model on a dataset. With `{ weights: "master" }`, it uses the float32
         * masters of variables with master weights instead of their rounded values; the
         * difference shows what the narrow dtypes cost.
         */
        evaluate(dataset: data.Dataset, options?: WeightsOptions): Promise<EvaluationLogs>;
        /**
         * Inputs include the batch dimension. Pass and receive arrays for several inputs or
         * outputs. `options` as for `evaluate`.
         */
        predict(input: data.Tensor, options?: WeightsOptions): Promise<data.Tensor>;
        predict(inputs: data.Tensor[], options?: WeightsOptions): Promise<data.Tensor[]>;
        /**
         * Saves the model: the graph that its layers, losses and metrics made, and every
         * weight in its own dtype (a narrow weight is saved narrow, as every forward pass and
         * `evaluate` used it). The backward pass and the optimizer's update are built again
         * when it is loaded. Loading needs none of the layer classes.
         */
        export(callback: ChunkCallback, options?: ExportOptions): Promise<void>;
        /**
         * Copies weights from a saved model into this one, matched by variable name
         * ("<layer name>/<variable name>"), to reuse trained layers. Shapes must be equal;
         * dtypes are converted. `strict` (default true) requires the same weights on both
         * sides; false copies those that match. Optimizer state is not touched.
         */
        loadWeights(source: ModelSource, options?: { strict?: boolean }): Promise<void>;
        /**
         * Shows what the compiler chose for the training step on a resource (default: the
         * primary resource), and the memory that step needs for the batch size of the last
         * training step (1 before any training).
         */
        plan(resourceId?: string): Plan;
        /**
         * What the compiler has to tell about the model on a resource (default: the primary
         * one), over all its steps: warnings first, then infos. For example, that fp8_e4m3 is
         * calculated in float32 there, or that float64 runs on the host of a GPU. A model with
         * errors is not created: `model.create` rejects with an `errors.CompileError` that
         * lists them.
         */
        diagnostics(resourceId?: string): Diagnostic[];
        /**
         * Frees weights, optimizer state and executables on every resource, and gives the
         * model's layers back for use in another model. Safe to call more than once, and
         * after a resource of the model was removed. Called from a callback of `fit`, it
         * stops the training: the layers are given back at once, the memory once `fit` has
         * ended. An `evaluate` that is running then rejects.
         */
        dispose(): Promise<void>;
        [Symbol.asyncDispose](): Promise<void>;
    }

    export function create(options: ModelOptions): Promise<Model>;

    /**
     * Loads a model saved with `Model.export`. It trains as the saved model did, and a
     * checkpoint resumes where it stopped. The file is checked before anything is allocated
     * for it; a damaged one is refused with a message that says what is wrong.
     */
    export function load(source: ModelSource, options?: LoadOptions): Promise<Model>;
}

export namespace errors {
    export class GradWeaverError extends Error {}

    /**
     * `model.create` could not compile the model for a resource. `diagnostics` lists every
     * problem found in every step, not only the first; the message has one line per error.
     */
    export class CompileError extends GradWeaverError {
        constructor(diagnostics: model.Diagnostic[]);
        readonly diagnostics: model.Diagnostic[];
    }

    /** A device allocation failed. */
    export class OutOfMemoryError extends GradWeaverError {
        constructor(resource: string, bytes: number, options?: ErrorOptions);
        readonly resource: string;
        readonly bytes: number;
    }

    /**
     * A device or the channel to a remote peer disappeared. A model also rejects with it
     * when its resource was removed with `backend.removeResource`.
     */
    export class ResourceLostError extends GradWeaverError {
        constructor(resource: string, reason?: string);
        readonly resource: string;
    }
}

export interface MemoryInfo {
    /** Live tensors owned by user code. */
    tensors: number;
    /** Bytes in use per resource id; "host" is JavaScript memory. */
    bytes: Record<string, number>;
}

export const version: string;

/** Reports live tensors and memory in use. */
export function memory(): MemoryInfo;

declare const gw: {
    version: string;
    /** Reports live tensors and memory in use. */
    memory(): MemoryInfo;
    backend: typeof backend;
    data: typeof data;
    dtypes: typeof dtypes;
    ops: typeof ops;
    activations: typeof activations;
    initializers: typeof initializers;
    layers: typeof layers;
    losses: typeof losses;
    metrics: typeof metrics;
    optimizers: typeof optimizers;
    model: typeof model;
    errors: typeof errors;
};

export default gw;
