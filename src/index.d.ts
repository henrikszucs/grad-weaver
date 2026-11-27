/// <reference lib="esnext.disposable" />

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
 */
declare module "gradweaver" {
    /** Dimensions of a tensor. In layer options and loader results the batch dimension is left out. */
    export type Shape = number[];

    /** Name of a registered data type. Built in: "float32", "int32", "bool". */
    export type DType = "float32" | "int32" | "bool" | (string & {});

    export type TypedArray =
        | Float32Array
        | Float64Array
        | Int8Array
        | Uint8Array
        | Int16Array
        | Uint16Array
        | Int32Array
        | Uint32Array;

    /** Receives a saved model piece by piece. `file` names the file the chunk belongs to. */
    export type ChunkCallback = (chunk: Uint8Array, file: string) => void | Promise<void>;

    /** Where a saved model is read from. */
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
            /** Backend-specific settings. For "remote": `{ channel, resource }`. */
            options?: Record<string, unknown>;
        }

        export interface ResourceInfo {
            id: string;
            /** The backend in use; for "auto", the one that was picked. */
            backend: BackendName;
            /** Device features that kernels can require. */
            features: string[];
            /** Data types the device can compute in. */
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

        /** Frees the device and everything on it. */
        export function removeResource(id: string): Promise<void>;

        export function listResources(): ResourceInfo[];

        /** Lets the instance at the other end of `channel` use the given local resources. */
        export function offerResources(channel: Channel, options: { resources: string[] }): void;
    }

    export namespace data {
        export interface TensorOptions {
            /** Default: taken from the typed array; "float32" for a plain array. */
            dtype?: DType;
        }

        export class Tensor {
            constructor(data: TypedArray | number[], shape: Shape, options?: TensorOptions);
            readonly shape: Shape;
            readonly dtype: DType;
            readonly disposed: boolean;
            /** Reads the values back from whichever device holds them, optionally converted. */
            data(dtype?: DType): Promise<TypedArray>;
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
            /** Seed for `shuffle` and `split`. */
            seed?: number;
            /** Most host memory, in bytes, that loaded samples may occupy. */
            cacheMemory?: number;
            /** Samples per batch. Default: 1. */
            batch?: number;
            /** Reorder the definitions before every epoch. Default: false. */
            shuffle?: boolean;
            /** Skip a last batch that is smaller than `batch`. Default: false. */
            dropRemainder?: boolean;
            /** Loader calls that may run at once. Default: 1. */
            concurrency?: number;
        }

        export class Dataset<Definition = any> {
            constructor(loader: (definition: Definition) => Promise<Sample>, options?: DatasetOptions);
            /** Number of definitions. */
            readonly size: number;
            add(...definitions: Definition[]): void;
            /** Moves a random share of the definitions into a new dataset and returns it. */
            split(ratio: number): Dataset<Definition>;
        }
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
            readonly dtype: DType;
            readonly trainable: boolean;
        }

        export interface VariableOptions {
            /** Default: zeros. */
            initializer?: initializers.Initializer;
            /** Default: "float32". */
            dtype?: DType;
            /** Default: true. */
            trainable?: boolean;
        }

        export type Operand = SymbolicTensor | number;

        /** Emits ops into the graph. More ops are added as the op catalog grows. */
        export interface OpBuilder {
            constant(value: number | number[] | TypedArray, shape?: Shape, dtype?: DType): SymbolicTensor;
            read(variable: Variable): SymbolicTensor;
            assign(variable: Variable, value: SymbolicTensor): void;
            /** Size of one dimension as a run-time scalar; the way to get the batch size. */
            dim(x: SymbolicTensor, axis: number): SymbolicTensor;
            cast(x: SymbolicTensor, dtype: DType): SymbolicTensor;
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
            /** Passes the value through and blocks the gradient. */
            stopGradient(x: SymbolicTensor): SymbolicTensor;
        }
    }

    export namespace activations {
        export type ActivationFunction = (x: ops.SymbolicTensor, ops: ops.OpBuilder) => ops.SymbolicTensor;

        /** A registered name such as "relu", or a function. */
        export type Activation = string | ActivationFunction;

        /** Registers an activation under a name. */
        export function define(name: string, activation: ActivationFunction): void;
    }

    export namespace initializers {
        export interface InitializerOptions {
            /** Default: derived from the model, so runs are repeatable. */
            seed?: number;
        }

        export class Initializer {
            constructor(options?: InitializerOptions);
        }

        export class Zeros extends Initializer {}
        export class HeNormal extends Initializer {}
    }

    export namespace layers {
        export interface LayerOptions {
            /** Default: generated from the class name and a counter, e.g. "dense_1". */
            name?: string;
            /** `false` freezes the layer's variables. Default: true. */
            trainable?: boolean;
            /** Input shape without the batch dimension. Makes this layer a model input. */
            shape?: Shape;
            /** Dtype of the input, used together with `shape`. Default: "float32". */
            dtype?: DType;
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
            /** Adds a term to the training loss, e.g. a weight regularizer. */
            addLoss(value: ops.SymbolicTensor): void;
        }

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
    }

    export namespace optimizers {
        export interface OptimizerOptions {
            /** A number, or a function of the step number. Default: 0.001. */
            learningRate?: number | ((step: number) => number);
            /** Scale gradients down when their global norm exceeds this. Default: off. */
            clipNorm?: number;
        }

        export class Optimizer {
            constructor(options?: OptimizerOptions);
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
            /** What to do when a backend lacks an op. Default: "error". */
            fallback?: "error" | `resource:${string}`;
            /** Default float dtype of the model. Default: "float32". */
            precision?: DType;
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

        export interface LoadOptions extends Partial<TrainingOptions> {
            resources?: string[];
            compile?: CompileOptions;
        }

        export interface Logs {
            losses: { train: number[]; val: number[] };
            metrics: { train: number[]; val: number[] };
        }

        export interface EvaluationLogs {
            losses: number[];
            metrics: number[];
        }

        export interface FitOptions {
            epochs: number;
            validationData?: data.Dataset;
            /** Stops training after the current step. `fit` then resolves with the epochs finished so far. */
            signal?: AbortSignal;
            /** `fit` waits for a callback that returns a Promise. */
            callbacks?: {
                onEpochEnd?: (epoch: number, logs: Logs) => void | Promise<void>;
                onBatchEnd?: (batch: number, logs: EvaluationLogs) => void | Promise<void>;
            };
        }

        export interface ExportOptions {
            /** Default: "gradweaver". "pytorch" writes a Python module and a safetensors file. */
            format?: "gradweaver" | "pytorch";
            /** Also save optimizer state, so that training can resume. Default: false. */
            optimizer?: boolean;
        }

        export interface PlanNode {
            op: string;
            layer: string;
            kernel: string;
            dtype: DType;
            layout: string;
        }

        export interface Plan {
            nodes: PlanNode[];
            /** Planned peak device memory, in bytes. */
            peakMemory: number;
        }

        export class Model {
            /** Resolves to one `Logs` entry per finished epoch. */
            fit(dataset: data.Dataset, options: FitOptions): Promise<Logs[]>;
            evaluate(dataset: data.Dataset): Promise<EvaluationLogs>;
            /** Inputs include the batch dimension. Pass and receive arrays for several inputs or outputs. */
            predict(input: data.Tensor): Promise<data.Tensor>;
            predict(inputs: data.Tensor[]): Promise<data.Tensor[]>;
            /** Saves the model: architecture and weights. */
            export(callback: ChunkCallback, options?: ExportOptions): Promise<void>;
            /** Copies weights from a saved model into this one, matched by variable name. */
            loadWeights(source: ModelSource, options?: { strict?: boolean }): Promise<void>;
            /** Shows what the compiler chose for a resource. Default: the primary resource. */
            plan(resourceId?: string): Plan;
            /** Frees weights, optimizer state and executables on every resource. */
            dispose(): Promise<void>;
            [Symbol.asyncDispose](): Promise<void>;
        }

        export function create(options: ModelOptions): Promise<Model>;

        /** Loads a model saved with `Model.export`. Training options replace the saved ones. */
        export function load(source: ModelSource, options?: LoadOptions): Promise<Model>;
    }

    export namespace errors {
        export class GradWeaverError extends Error {}

        /** A device allocation failed. */
        export class OutOfMemoryError extends GradWeaverError {
            readonly resource: string;
            readonly bytes: number;
        }

        /** A device or the channel to a remote peer disappeared. */
        export class ResourceLostError extends GradWeaverError {
            readonly resource: string;
        }
    }

    export interface MemoryInfo {
        /** Live tensors owned by user code. */
        tensors: number;
        /** Bytes in use per resource id; "host" is JavaScript memory. */
        bytes: Record<string, number>;
    }

    const gw: {
        version: string;
        /** Reports live tensors and memory in use. */
        memory(): MemoryInfo;
        backend: typeof backend;
        data: typeof data;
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
}
