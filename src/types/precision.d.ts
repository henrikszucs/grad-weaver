// The `precision` namespace: narrower float dtypes for a trained model's weights and layer
// outputs, to make it smaller while it stays accurate (docs/plans/2026-12-01-precision-optimization.md).
// A plan says which dtypes; planOf() gives the one a model has, apply() makes a model with
// another, and suggest() finds one from measurements.

import { data } from "./data.js";
import { model } from "./model.js";
import { optimizers } from "./optimizers.js";
import { DType, DTypeLike, Shape } from "./shared.js";

export namespace precision {
    /**
     * A dtype for weights, by variable name ("dense/kernel"), and for the outputs of layers, by
     * layer name: float dtypes, such as "float16", "bfloat16", "fp8_e4m3", "fp8_e5m2",
     * "fp4_e2m1", or another by name or `dtypes.Float`. What a plan leaves out keeps its dtype.
     * Weights are the variables a model trains, not its other state (a normalization layer's
     * running averages, the metrics', the optimizer's). A layer's outputs are the float values
     * it makes that other layers, losses or the model's outputs use; every one gets the dtype.
     */
    export interface Plan {
        weights: Record<string, DType>;
        activations: Record<string, DType>;
    }

    /** A plan to apply: either part may be left out, and dtypes given as objects too. */
    export interface PlanLike {
        weights?: Record<string, DTypeLike>;
        activations?: Record<string, DTypeLike>;
    }

    /**
     * The plan a model has now: the dtype of every weight it trains and of every layer's float
     * outputs. Where the names of a plan come from.
     */
    export function planOf(model: model.Model): Plan;

    export interface ApplyOptions {
        /** Default: the model's. */
        resources?: string[];
        /** Default: the model's. */
        compile?: model.CompileOptions;
        /**
         * Default: a new one of the model's optimizer's settings. Needed to train where those
         * cannot be saved (a class of your own, a learning rate given as a function).
         */
        optimizer?: optimizers.Optimizer;
    }

    /**
     * A new model with the dtypes of `plan`; the model itself does not change. A plan rounds
     * values and never changes how an op calculates: each op of the new model calculates in the
     * dtype it did, from values rounded to the plan's dtypes (where it reads them directly, they
     * take less memory; where it cannot, it gets them back in its own dtype). So the new model's
     * results are those of the model with its weights and layer outputs rounded ("fake
     * quantization"), bit for bit on a CPU. A narrowed weight keeps its values in a master (in
     * float32 for a float32 weight), which `fit()` trains through the rounding (the gradient
     * passes straight through it): fine-tuning is `fit()` on the new model.
     * `evaluate()` and `predict()` with `{ weights: "master" }` use the masters unrounded.
     * Saved, the narrowed weights take their dtypes' bits; the new model loads as any other.
     * Its losses and metrics are the model's; its optimizer starts afresh.
     */
    export function apply(model: model.Model, plan: PlanLike, options?: ApplyOptions): Promise<model.Model>;

    /**
     * What `suggest()` may give up, in absolute numbers: at most one of the first three, and at
     * least one key.
     */
    export interface Goal {
        /** The model's loss (its losses summed, weighted as in training) may rise by this much. */
        maxLossRise?: number;
        /** A metric where higher is better (accuracy, PSNR) may fall by this much. */
        maxMetricDrop?: number;
        /** A metric where lower is better (mean absolute error) may rise by this much. */
        maxMetricRise?: number;
        /** Which of the model's metrics `maxMetricDrop` and `maxMetricRise` mean. Default 0. */
        metric?: number;
        /**
         * At most this many bytes (as `minimize` measures). With an accuracy key, the narrowing
         * stops once the model is this small; alone, the most accurate plan of this size.
         */
        maxBytes?: number;
    }

    export interface SuggestOptions {
        /** What the model is measured on (with `evaluate()`): not the training data. */
        data: data.Dataset;
        goal: Goal;
        /** The dtypes to try. Default: "float16", "bfloat16", "fp8_e4m3", "fp8_e5m2". */
        dtypes?: DTypeLike[];
        /**
         * "file" (the default): the weights as a saved file holds them, at their dtypes' bits;
         * layer outputs do not count. "memory": the weights and one batch of layer outputs as
         * the device of `resource` stores them (on a CPU, bfloat16 and fp8 take 4 bytes, so only
         * float16 saves). What saves nothing is left as it is.
         */
        minimize?: "file" | "memory";
        /** Where the model is measured, and whose memory counts. Default: the model's first. */
        resource?: string;
    }

    /** What a model measures. */
    export interface Measure {
        loss: number;
        metrics: number[];
        /** The weights as a saved file holds them. */
        fileBytes: number;
        /** The weights and one batch of layer outputs, as the device stores them. */
        memoryBytes: number;
        /** The peak memory of the prediction step's plan (`model.plan()`). */
        planBytes: number;
    }

    /** One weight or layer of a suggestion. */
    export interface TensorReport {
        kind: "weight" | "activation";
        /** The variable's or the layer's name. */
        name: string;
        /** For a layer, its first float output's, without the batch dimension. */
        shape: Shape;
        dtype: DType;
        planned: DType;
        bytes: { before: number; planned: number };
        /** The largest magnitude it had on the data. */
        largest: number;
        /** How much worse the goal's measure became with only this one narrowed, per dtype tried. */
        cost: Record<string, number>;
    }

    export interface Suggestion {
        plan: Plan;
        /** False if no plan meets the goal; `plan` is then the closest. */
        goalMet: boolean;
        baseline: Measure;
        planned: Measure;
        tensors: TensorReport[];
        /** How many times the model was evaluated on the data. */
        evaluations: number;
        /** The planned model's diagnostics on the resource: where a dtype is calculated in a wider one. */
        diagnostics: model.Diagnostic[];
    }

    /**
     * Finds the plan with the fewest bytes that keeps to the goal, from measurements on `data`:
     * each weight and layer output alone in each dtype, then narrowing greedily, the most bytes
     * per cost first, checked on the data at every step. The model does not change; apply the
     * plan (or an edited one) with `apply()`. Its outputs keep their dtypes.
     */
    export function suggest(model: model.Model, options: SuggestOptions): Promise<Suggestion>;
}
