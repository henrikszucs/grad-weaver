// The `precision` namespace: narrower dtypes for a trained model's weights and layer outputs, to
// make it smaller while it stays accurate (docs/plans/done/2026-12-01-precision-optimization.md;
// int8 and int4 weights: docs/plans/done/2026-12-06-integer-weights.md).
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
     *
     * A weight of two dimensions or more (a Dense layer's kernel, a Conv2D layer's) may also be
     * "int8" or "int4": integer codes with one scale per channel of its last axis, the largest
     * magnitude in the channel over the largest code (127, 7), as `export()` with `quantize`
     * makes them. Biases, normalization parameters and layer outputs keep float dtypes.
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
        /**
         * Default: the model's. With `precision`, every weight and layer output in float32 that
         * the plan leaves out gets that dtype too.
         */
        compile?: model.CompileOptions;
        /**
         * Default: a new one of the model's optimizer's settings. Needed to train where those
         * cannot be saved (a class of your own, a learning rate given as a function).
         */
        optimizer?: optimizers.Optimizer;
        /**
         * Default: the model's. On other `resources`, what it says about those that are gone (a
         * layer's resource, numbers as `shares`) is left to the library.
         */
        distribution?: model.ModelOptions["distribution"];
    }

    /**
     * A new model with the dtypes of `plan`; the model itself does not change. A plan rounds
     * values: each op of the new model calculates in the dtype it did, from values rounded to the
     * plan's dtypes (where it reads them directly, they take less memory; where it cannot, it gets
     * them back in its own dtype), but the matrix products, convolutions and attention of a layer
     * whose outputs the plan makes "float16" or "bfloat16", which calculate in that dtype (operands
     * rounded to it, float32 sums on a GPU), forward and backward, as PyTorch's autocast has them,
     * so that GPUs run them on their matrix units. So the new model's results are those of the
     * model with its weights and layer outputs rounded ("fake quantization"), and such products
     * rounded, bit for bit on a CPU. A narrowed weight keeps its values in a master (in float32
     * for a float32 weight), which `fit()` trains through the rounding (the gradient
     * passes straight through it): fine-tuning is `fit()` on the new model; an "int8" or "int4"
     * weight takes its scales anew from the master at every step. `evaluate()` and `predict()`
     * with `{ weights: "master" }` use the masters unrounded. Saved, the narrowed weights take
     * their dtypes' bits (an "int8" or "int4" weight as codes and scales, which the file of
     * `export()` with `quantize` holds too: the same values, bit for bit on a CPU); a checkpoint
     * (`{ optimizer: true }`) holds the masters, and resumes exactly. The new model loads as any
     * other. Its losses and metrics are the model's; its optimizer starts afresh.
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
         * The weights may take at most this many bytes in a file. With an accuracy key, the
         * narrowing stops once they are this small; alone, the most accurate plan of this size.
         */
        maxBytes?: number;
    }

    export interface SuggestOptions {
        /** What the model is measured on (with `evaluate()`): not the training data. */
        data: data.Dataset;
        goal: Goal;
        /**
         * The dtypes to try. Default: "float16", "bfloat16", "fp8_e4m3", "fp8_e5m2"; add
         * "fp4_e2m1" or another float for still fewer bytes, and "int8" and "int4" for codes
         * with a scale per channel (see `Plan`). A weight tries the floats that its dtype holds
         * exactly, and "int8" and "int4" if it has two dimensions or more and is float32 or
         * float64; of those, the ones that take fewer bytes, an "int8" or "int4" weight's
         * scales counted.
         */
        dtypes?: DTypeLike[];
        /** Where the model is measured. Default: the model's first resource. */
        resource?: string;
    }

    /** What a model measures on the data. */
    export interface Measure {
        /** Its losses summed, weighted as in training. */
        loss: number;
        metrics: number[];
        /** The bytes its weights take in a file (an "int8" or "int4" weight's with its scales). */
        fileBytes: number;
        /**
         * The peak memory its prediction step plans for one batch of the data on the resource
         * (null on another instance's). Narrowed weights keep their masters, and each step rounds
         * them anew, so a plan makes this larger, not smaller.
         */
        memoryBytes: number | null;
    }

    /** One weight of a suggestion. */
    export interface TensorReport {
        kind: "weight";
        /** The variable's name. */
        name: string;
        shape: Shape;
        dtype: DType;
        planned: DType;
        /** Its bytes in a file (an "int8" or "int4" weight's codes and scales). */
        bytes: { before: number; planned: number };
        /** The largest magnitude among its values, as the model keeps them (a master's, unrounded). */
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
     * Finds the plan whose weights take the fewest bytes in a file and that keeps to the goal,
     * from measurements on `data`: each weight alone in each dtype, then narrowing greedily, the
     * most bytes per cost first, every step measured on the data. The measurements are exact: on
     * a CPU, each cost reported is what the applied plan gives, bit for bit. The model does not
     * change; apply the plan (or an edited one) with `apply()`, and fine-tune it with `fit()`.
     * Layer outputs are not suggested (rounding them saves no memory yet: see the plan in
     * docs/plans/); a plan of one's own may still narrow them.
     */
    export function suggest(model: model.Model, options: SuggestOptions): Promise<Suggestion>;
}
