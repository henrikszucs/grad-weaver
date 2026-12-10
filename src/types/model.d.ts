// The `model` namespace: the options of creating, loading, training, evaluating and saving a
// model and the logs they give back; what the compiler reports (`plan()`, `diagnostics()`); and
// the `Model` class, with `create` and `load`. It stays one block in one file, as every
// namespace does (see src/index.d.ts), hence its length.

/// <reference lib="esnext.disposable" />

import { data } from "./data.js";
import { layers } from "./layers.js";
import { losses } from "./losses.js";
import { metrics } from "./metrics.js";
import { optimizers } from "./optimizers.js";
import { ChunkCallback, DType, DTypeLike, ModelSource } from "./shared.js";

export namespace model {
    /**
     * An option that the options objects of this namespace do not have (a misspelt one, say) is
     * refused with a TypeError that lists theirs: those of `create`, `load` and their `compile`,
     * of `fit` and its `callbacks`, `evaluate`, `predict`, `export` and `loadWeights`.
     */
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
         * What to do when a GPU backend has no kernel at all for an op (after composite ops are
         * lowered), as for an op of a plugin with kernels for other backends: "error" (the
         * default) makes `model.create` reject with a CompileError that names the ops;
         * "resource:<id>" runs them on that resource of this instance instead: a "js" one on the
         * CPU, with the rest of the work the GPU leaves to the CPU; another ("wasm", another GPU)
         * each op as a step of its own there, values moving between the two through the host
         * (slow: for what would not run otherwise). The resource cannot be a "remote" one; in a
         * model on several resources it may be one of them, which then runs without a fallback.
         * On another instance's resource ("remote"), that instance runs them on its CPU,
         * whichever resource is named. The CPU backends have a kernel for every op and
         * need none, and work that a GPU backend puts on the CPU by design (float64, dtypes it
         * cannot calculate exactly, small work) needs none either. `model.diagnostics()` names
         * the ops a fallback runs ("op-on-fallback").
         */
        fallback?: "error" | `resource:${string}`;
        /**
         * The model's float dtype: every trained weight and every layer output in float32 (the
         * default) gets this float dtype instead ("float16", "bfloat16", "fp8_e4m3", ...), as
         * the uniform precision plan of `precision.apply` gives it: values are rounded to it, ops
         * calculate as they did, and the weights train through float32 masters. What a layer
         * chose for itself (a float64 weight, say) stays. A plan applied later overrides it
         * tensor by tensor; `precision.apply` takes it too, under its plan's own entries.
         * Weights in "int8" or "int4" are a plan's, not this option's. Default: "float32".
         */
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
        /**
         * Resource ids; the first is the primary. Default: a "js" resource, added if needed.
         * Several resources share the work (data parallelism): each batch is split into shares,
         * as equal as can be, and each resource computes its share's gradients; they are
         * averaged, weighted by the shares' sizes, the primary alone updates the weights and
         * gives them to the others, so all hold the same ones. The resources may have different
         * backends (a GPU and the CPU). Results differ from one resource's only by the order of
         * additions, and where something depends on a batch as a whole: BatchNormalization's
         * statistics are a share's, and Dropout draws a share's own numbers. A metric's
         * accumulators are added up over the resources. predict() runs on the primary;
         * evaluate() splits its batches too. Saving, plan() and diagnostics() work as on one
         * resource (the latter two per resource). A resource of another instance ("remote") is
         * used as a local one. When a resource other than the primary is lost, the model's calls
         * reject with a `ResourceLostError` until it is removed (`backend.removeResource`);
         * then the model goes on without it, from the weights of the last step that finished.
         */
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
        /** As for create(); a checkpoint resumes on any number of resources. */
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
         * `onBatchEnd` gets the losses of that batch, and the metrics of the epoch so far,
         * and sees the model as that batch left it. On a GPU it therefore makes every step wait
         * for its results before the next one starts; without it, a step's work reaches the GPU
         * while the losses of the step before are read back, which trains faster.
         */
        callbacks?: {
            onEpochEnd?: (epoch: number, logs: Logs) => void | Promise<void>;
            onBatchEnd?: (batch: number, logs: EvaluationLogs) => void | Promise<void>;
        };
    }

    export interface ExportOptions {
        /**
         * Default: "gradweaver", one file "model.gw". "pytorch" writes two files: "model.py", a
         * PyTorch module (a class Model(nn.Module) with one submodule per layer, and a
         * `load(path)` that makes one with the weights), and "model.safetensors", its weights.
         * Its forward() is the model's inference pass, what `predict()` computes, with images
         * channels last; trained weights are parameters, so it can be trained on in PyTorch.
         * Every dtype that PyTorch has can be exported (int4 codes of a quantized model are
         * kept in int8); a model that calculates in a dtype PyTorch lacks, or that uses an op
         * of training steps only, is refused. Not with `optimizer: true`.
         */
        format?: "gradweaver" | "pytorch";
        /**
         * Make a checkpoint, from which training resumes exactly: also save the optimizer's
         * state and settings, the float32 masters of narrow weights, and the training
         * counters. A scaled weight (`ops.Variable.dtype`) is saved by its master, where a
         * model file holds its codes and scales. Default: false.
         */
        optimizer?: boolean;
        /**
         * Save the matrices and kernels (trained weights of two dimensions or more, in float16,
         * float32 or float64) as integer codes with one scale per channel of the last axis
         * (symmetric, see `ops.quantize`): a file about 4 ("int8") or 8 ("int4") times
         * smaller, whose model calculates with the values the codes stand for, and trains only
         * its other weights. Biases, normalization parameters and narrow weights are saved as
         * they are, and scaled weights keep their own codes. Not with `optimizer: true`.
         * Default: none.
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
        /**
         * The dtype the kernel sums in, where it sums (a product, a reduction): on a CPU,
         * float64 for floats. As the kernel declares it (`backend.KernelDefinition.dtypes`).
         */
        accumulateDType: DType;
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
     * - "op-on-fallback": the device's backend has no kernel for `ops`, so they run on
     *   `fallback`, the resource of `compile.fallback`, values moving between the two through
     *   the host.
     * - "master-weights" (an info): `variables` of `dtype` are kept and trained in
     *   `masterDType`, and every forward pass uses them rounded to `dtype`.
     * - "many-ops" (a warning): a layer is more than 10,000 ops in a pass, which is slow to
     *   compile and to run: a recurrent layer unrolled over long sequences (`layers`).
     * - "kernel-missing", "kernel-not-found", "kernel-not-usable", "kernel-not-applicable": the
     *   errors of kernel selection and of the compile option `kernels`.
     */
    export type DiagnosticCode =
        | "dtype-widened" | "dtype-on-host" | "op-on-host" | "op-on-fallback" | "master-weights" | "many-ops"
        | "kernel-missing" | "kernel-not-found" | "kernel-not-usable" | "kernel-not-applicable"
        | (string & {});

    /** Something the compiler has to tell about a model on a resource. */
    export interface Diagnostic {
        /**
         * "error": the model cannot run there. "warning": it runs, but not as its dtypes
         * suggest, or slowly (a layer of many ops, "many-ops"). "info": the same, caused only by built-in parts (losses, metrics and the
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
        /** "op-on-fallback": the resource that runs `ops`. */
        fallback?: string;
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
         * outputs. `options` as for `evaluate`. The outputs are where the inputs are: on the
         * primary resource when it is a GPU and every input is on it (`data.Tensor.to()`), with
         * no copy through the host either way; else on the host, and an input on another
         * resource is read back first.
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
         * dtypes are converted. A weight that the file holds as int8 or int4 codes with scales
         * (a quantized export, or a weight a precision plan made "int8" or "int4") gets the
         * values they stand for. `strict` (default true) requires the same weights on both
         * sides; false copies those that match. Optimizer state is not touched.
         */
        loadWeights(source: ModelSource, options?: { strict?: boolean }): Promise<void>;
        /**
         * Shows what the compiler chose for the training step on a resource (default: the
         * primary resource), or for the prediction step of a model that cannot train, and the
         * memory that step needs for the batch size of the last training step (1 before any
         * training).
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
