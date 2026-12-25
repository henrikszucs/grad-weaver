// The `optimizers` namespace: the base class of optimizers, which custom optimizers extend, SGD,
// RMSprop, Adagrad, Adadelta, Adam, AdamW, Adamax, Nadam, Lion, and the learning-rate schedules
// (`optimizers.schedules`).

import { ops } from "./ops.js";

export namespace optimizers {
    /** A learning rate: a number, a schedule, or a function of the step number (0 for the first). */
    export type LearningRate = number | schedules.LearningRateSchedule | ((step: number) => number);

    /**
     * A built-in optimizer refuses an option it does not have with a TypeError, and a number
     * that is not finite; a class of one's own takes any option.
     */
    export interface OptimizerOptions {
        /**
         * A number, a schedule (`optimizers.schedules`), or a function of the step number. A model
         * file keeps a number or a built-in schedule, not a function nor a schedule of one's own
         * (the optimizer is then given again when loading). Default: 0.001 (SGD: 0.01); in form
         * "pytorch", torch.optim's (SGD, Adam and AdamW: 0.001; RMSprop and Adagrad: 0.01;
         * Adamax and Nadam: 0.002; Adadelta: 1).
         */
        learningRate?: LearningRate;
        /** Scale gradients down together when their global norm exceeds this. Default: off. */
        clipNorm?: number;
        /**
         * Clip each value of each gradient to [-clipValue, clipValue], in the gradient's dtype,
         * before `clipNorm` if both are given. Default: off.
         */
        clipValue?: number;
        /**
         * Decoupled weight decay: in every step, each trained variable first loses this share of
         * its value per unit of the learning rate (`w -= learningRate * weightDecay * w`, with the
         * learning rate of that step), and then gets the optimizer's update. A variable with
         * master weights decays its master. In form "pytorch" the decay is added to the gradient
         * instead, `g + weightDecay * w`, before the optimizer's rule, as torch.optim's
         * `weight_decay` is (but AdamW's, which stays decoupled). A non-negative number. Default:
         * 0 (AdamW: 0.004; in form "pytorch" 0.01).
         */
        weightDecay?: number;
        /**
         * Parts of variable names: a variable whose name holds one is not decayed
         * (`["bias", "gamma", "beta"]` for biases and normalizations, say). Default: none.
         */
        excludeFromWeightDecay?: string[];
        /**
         * Keeps a running average of every weight the optimizer trains (an exponential moving
         * average): after each update, `average = decay · average + (1 - decay) · weight`; the
         * first update makes it the weight. Training does not read the averages; `predict`,
         * `evaluate`, `generate` and `getWeights` read them with `{ weights: "average" }`, and `export`
         * writes them with `{ average: true }`: a model of the averaged weights often predicts
         * better than the last weights (diffusion models and GANs are sampled so). `decay`: from
         * 0 up to, not including, 1 (0.999, say). The averages take one more copy of the trained
         * weights, as the weights are kept; a checkpoint holds them, a model file does not (a
         * model loaded from one starts its averages from its weights). Default: none.
         */
        ema?: { decay: number };
        /**
         * How many batches make one update: their gradients are added up, each times its number
         * of samples (where its one loss divides by the samples' weights, times their sum), and
         * the optimizer runs on the mean once the last of them has run. So 8 batches of 32 train
         * as one of 256, apart from the order of additions and from layers that look at a batch
         * (BatchNormalization, Dropout), with the memory of a batch of 32 and one more copy of
         * the trained weights. The learning rate and the optimizer's own count go by updates, a
         * group goes on over epochs and calls of `fit`, and a checkpoint keeps its sums. Not in
         * a model in sections or in rounds; the optimizers of a model's phases have the same
         * number. Default: 1.
         */
        accumulationSteps?: number;
        /**
         * Whose optimizer of the same name this one is: "keras", the rules and defaults of
         * Keras's, or "pytorch", those of torch.optim's class, so that a PyTorch recipe ports
         * as written: `torch.optim.SGD(params, lr, momentum=0.9, weight_decay=5e-4)` is
         * `new SGD({ learningRate: lr, momentum: 0.9, weightDecay: 5e-4, form: "pytorch" })`.
         * Form "pytorch" adds the weight decay to the gradient (but AdamW's), takes torch.optim's
         * defaults (each class's options say which), and its rule where it differs: SGD's and
         * RMSprop's buffers without the learning rate, so that a schedule steps as PyTorch's
         * scheduler does, and epsilon where torch.optim adds it (RMSprop, Adagrad, Adamax). Each
         * is checked against torch 2.14.1. Lion has no form "pytorch". Default: "keras".
         */
        form?: "keras" | "pytorch";
        /**
         * Loss scaling, as PyTorch's GradScaler does it, so that float16 gradients too small for
         * float16 do not become 0: the loss is multiplied by a scale before the backward pass,
         * and the update divides the gradients by it, in float32, before clipping. A step whose
         * gradients then hold a value that is not finite is skipped: it changes no weight, no
         * optimizer state and no count of updates, but batch normalizations' averages and the
         * metrics update, as in any step, and so does the count of steps that schedules go by.
         * The losses reported are the model's own, not scaled.
         * - "auto": "dynamic" where the training pass calculates anything in float16 (a
         *   precision plan of float16, float16 layers or weights), none elsewhere, whose update
         *   is then what it was without the option;
         * - "dynamic": GradScaler's: 65,536 to start, halved at a skipped step, doubled after
         *   2,000 steps without one;
         * - a number: a fixed scale, which still skips a step that is not finite;
         * - false: none;
         * - `{ initial, growthFactor, backoffFactor, growthInterval }`: a dynamic scale with these
         *   settings, those not given GradScaler's (65,536, 2, 0.5, 2,000).
         *
         * The scale is a float32 variable of the optimizer, "optimizer/lossScale" (with its count
         * of steps, "optimizer/lossScaleSteps"), which a checkpoint keeps; each phase's optimizer
         * has its own. A model trained in rounds ("syncEvery") cannot scale yet: replicas in
         * rounds by default divide every batch instead. Default: "auto".
         */
        lossScale?: LossScale;
    }

    /** The settings of loss scaling (`OptimizerOptions.lossScale`). */
    export type LossScale = "auto" | "dynamic" | false | number | { initial?: number; growthFactor?: number; backoffFactor?: number; growthInterval?: number };

    /** One trained variable and the gradient of the loss with respect to it. */
    export interface Update {
        variable: ops.Variable;
        /** Has the variable's shape and its `masterDType` (float32 for master weights). */
        gradient: ops.SymbolicTensor;
    }

    /** What `updateEach()` gives a rule for one variable. */
    export interface UpdateContext {
        variable: ops.Variable;
        /** The gradient, in `dtype`. */
        gradient: ops.SymbolicTensor;
        /** What the update is calculated in: the gradient's dtype, but "float32" at least. */
        dtype: string;
        /**
         * A variable of the optimizer's state for this variable, "optimizer/<variable>/<name>",
         * of its shape, in `dtype`, starting at `start` (default 0). A checkpoint saves it.
         */
        slot(name: string, start?: number): ops.Variable;
        /** A "float64" scalar of the graph (the learning rate, a coefficient of the step) in `dtype`. */
        scalar(value: ops.SymbolicTensor): ops.SymbolicTensor;
    }

    /**
     * Emits the update of the optimizer's state for one variable, and returns the new weight
     * from the weight, both in the context's `dtype`.
     */
    export type UpdateRule = (context: UpdateContext) => (weight: ops.SymbolicTensor) => ops.SymbolicTensor;

    export class Optimizer {
        constructor(options?: OptimizerOptions);
        readonly learningRate: LearningRate;
        readonly clipNorm?: number;
        readonly clipValue?: number;
        readonly weightDecay: number;
        readonly excludeFromWeightDecay: readonly string[];
        readonly accumulationSteps: number;
        /** Whose rules and defaults it follows, Keras's or torch.optim's. */
        readonly form: "keras" | "pytorch";
        /** The setting of the weights' running averages, or null. */
        readonly ema: { readonly decay: number } | null;
        /** The setting of loss scaling. */
        readonly lossScale: LossScale;
        /** The learning rate for an update (0 for the first one). */
        learningRateAt(step: number): number;
        /**
         * Clips each value of the gradients to `clipValue`, then scales them down together if
         * their global norm exceeds `clipNorm`.
         */
        protected clip(ops: ops.OpBuilder, gradients: ops.SymbolicTensor[]): ops.SymbolicTensor[];
        /**
         * Custom optimizers: emit the ops of one update, with an `ops.assign` for every
         * variable in `updates` and for the optimizer's own state, which is declared with
         * `scope.addVariable`. `learningRate` is a "float64" scalar of the graph. Here
         * `ops.read(variable)` gives what is kept, the master of a variable with master
         * weights, and the assigned value must have that dtype (`variable.masterDType`).
         * `updateEach()` does all of this around a rule, as the built-in optimizers do.
         */
        protected apply(
            scope: ops.VariableScope,
            ops: ops.OpBuilder,
            updates: Update[],
            learningRate: ops.SymbolicTensor
        ): void;
        /**
         * The number of updates so far, this one included, as a "float64" scalar of the graph,
         * counted in the variable "optimizer/step" (a checkpoint saves it). Call it once per
         * update.
         */
        protected updateCount(scope: ops.VariableScope, ops: ops.OpBuilder): ops.SymbolicTensor;
        /**
         * Emits each variable's update around `rule`: the gradient in the dtype of the update
         * (float32 at least), the rule's update of its state, then the weight read (the master
         * of a variable with master weights), decayed (`decayed()`), changed by the rule and
         * assigned in the dtype it is kept in. In form "pytorch" the weight is read first, and
         * the rule takes the gradient with the decay added, `g + weightDecay * w`.
         */
        protected updateEach(
            scope: ops.VariableScope,
            ops: ops.OpBuilder,
            updates: Update[],
            learningRate: ops.SymbolicTensor,
            rule: UpdateRule
        ): void;
        /**
         * The weight decayed by `weightDecay`, unless the variable is excluded; nothing is
         * emitted without a decay. `updateEach()` calls it; an `apply()` of one's own that does
         * not use `updateEach()` calls it to honour `weightDecay`.
         */
        protected decayed(
            ops: ops.OpBuilder,
            variable: ops.Variable,
            weight: ops.SymbolicTensor,
            learningRate: ops.SymbolicTensor
        ): ops.SymbolicTensor;
    }

    export interface SGDOptions extends OptimizerOptions {
        /**
         * How much of the velocity stays from step to step, from 0 to 1. With 0, no velocity is
         * kept. Default: 0.
         */
        momentum?: number;
        /**
         * Nesterov's momentum, which steps from where the velocity leads. In form "pytorch" it
         * needs a momentum above 0 and no dampening, as torch.optim's. Default: false.
         */
        nesterov?: boolean;
        /**
         * Form "pytorch" alone: the share of each gradient that does not go into the buffer,
         * from 0 to 1 (torch.optim's `dampening`). Default: 0.
         */
        dampening?: number;
    }

    /**
     * Gradient descent, as Keras's: `w -= learningRate * g`. With momentum, a velocity
     * `m = momentum * m - learningRate * g` and `w += m`; with Nesterov's, `w += momentum * m -
     * learningRate * g` from the new `m`. torch.optim's (form "pytorch") keeps a buffer without
     * the learning rate, `b = momentum * b + (1 - dampening) * g` (`b = g` on the first update),
     * and `w -= learningRate * b`, with Nesterov's `w -= learningRate * (g + momentum * b)`: the
     * two forms give the same steps only while the learning rate stays the same.
     */
    export class SGD extends Optimizer {
        constructor(options?: SGDOptions);
        readonly momentum: number;
        readonly nesterov: boolean;
        readonly dampening: number;
    }

    export interface RMSpropOptions extends OptimizerOptions {
        /**
         * Decay of the squared-gradient average (torch.optim's `alpha`), at least 0 and below 1.
         * Default: 0.9 (form "pytorch": 0.99).
         */
        rho?: number;
        /** How much of the velocity stays from step to step, from 0 to 1. Default: 0. */
        momentum?: number;
        /** Default: 1e-7 (form "pytorch": 1e-8). */
        epsilon?: number;
        /** Divide by the gradient's variance rather than its mean square. Default: false. */
        centered?: boolean;
    }

    /**
     * RMSprop, as Keras's: `v = rho * v + (1 - rho) * g²` and `w -= learningRate * g /
     * √(v + epsilon)`; centered, `√(v - a² + epsilon)` with the gradient's average `a`; with
     * momentum, the steps go into a velocity that moves the weight. torch.optim's (form
     * "pytorch") adds epsilon outside the square root, `d = √v + epsilon`, and keeps its buffer
     * without the learning rate: `b = momentum * b + g / d` and `w -= learningRate * b`.
     */
    export class RMSprop extends Optimizer {
        constructor(options?: RMSpropOptions);
        readonly rho: number;
        readonly momentum: number;
        readonly epsilon: number;
        readonly centered: boolean;
    }

    export interface AdagradOptions extends OptimizerOptions {
        /** Where the sum of squared gradients starts, at least 0. Default: 0.1 (form "pytorch": 0). */
        initialAccumulatorValue?: number;
        /** Default: 1e-7 (form "pytorch": 1e-10). */
        epsilon?: number;
        /**
         * Update t steps by `learningRate / (1 + (t - 1) * learningRateDecay)` (torch.optim's
         * `lr_decay`), at least 0. Default: 0.
         */
        learningRateDecay?: number;
    }

    /**
     * Adagrad (Duchi, Hazan & Singer 2011), as Keras's: `a += g²` and `w -= learningRate * g /
     * √(a + epsilon)`, so that each weight's steps shrink as its gradients add up. torch.optim's
     * (form "pytorch") adds epsilon outside the square root, `√a + epsilon`.
     */
    export class Adagrad extends Optimizer {
        constructor(options?: AdagradOptions);
        readonly initialAccumulatorValue: number;
        readonly epsilon: number;
        readonly learningRateDecay: number;
    }

    export interface AdadeltaOptions extends OptimizerOptions {
        /** Decay of both averages, at least 0 and below 1. Default: 0.95 (form "pytorch": 0.9). */
        rho?: number;
        /** Keeps the division stable, and starts the steps. Default: 1e-7 (form "pytorch": 1e-6). */
        epsilon?: number;
    }

    /**
     * Adadelta (Zeiler 2012), as Keras's and torch.optim's: `a = rho * a + (1 - rho) * g²`, the
     * change `Δ = -√(d + epsilon) * g / √(a + epsilon)`, `d = rho * d + (1 - rho) * Δ²` and `w +=
     * learningRate * Δ`: each weight's steps take the size of its recent changes. Its learning
     * rate is Keras's default, 0.001; the paper's and torch.optim's (form "pytorch") is 1.
     */
    export class Adadelta extends Optimizer {
        constructor(options?: AdadeltaOptions);
        readonly rho: number;
        readonly epsilon: number;
    }

    export interface AdamOptions extends OptimizerOptions {
        /** Default: 0.9. */
        beta1?: number;
        /** Default: 0.999. */
        beta2?: number;
        /** Default: 1e-7 (form "pytorch": 1e-8). */
        epsilon?: number;
        /**
         * AMSGrad (Reddi et al. 2018): divide by the largest second average so far, kept in a
         * variable of its own, instead of the average itself. Default: false.
         */
        amsgrad?: boolean;
    }

    /**
     * Adam (Kingma & Ba 2015), as published and as torch.optim's: Keras's adds ε before its bias
     * correction, which makes it up to 1 / √(1 − β₂) larger in the first steps. Form "pytorch"
     * adds the weight decay to the gradient, as torch.optim.Adam's `weight_decay` (L2); AdamW
     * keeps it decoupled.
     */
    export class Adam extends Optimizer {
        constructor(options?: AdamOptions);
        readonly beta1: number;
        readonly beta2: number;
        readonly epsilon: number;
        readonly amsgrad: boolean;
    }

    /** Adam's options; `weightDecay` defaults to 0.004 (form "pytorch": 0.01). */
    export type AdamWOptions = AdamOptions;

    /**
     * AdamW (Loshchilov & Hutter 2019), as in Keras and torch.optim: Adam with decoupled weight
     * decay, 0.004 by default (form "pytorch": 0.01). The decay does not pass through Adam's
     * averages, so it pulls every weight towards zero by the same share of its value, however
     * large its gradients are.
     */
    export class AdamW extends Adam {
        constructor(options?: AdamWOptions);
    }

    export interface AdamaxOptions extends OptimizerOptions {
        /** Decay of the gradient average, at least 0 and below 1. Default: 0.9. */
        beta1?: number;
        /** Decay of the largest gradient, at least 0 and below 1. Default: 0.999. */
        beta2?: number;
        /** Default: 1e-7 (form "pytorch": 1e-8). */
        epsilon?: number;
    }

    /**
     * Adamax (Kingma & Ba 2015), as Keras's: Adam with the largest recent gradient in place of the
     * root of the squared gradients' average: `m = beta1 * m + (1 - beta1) * g`, `u = max(beta2 *
     * u, |g|)` and `w -= learningRate * m / ((1 - beta1^t) * (u + epsilon))`. torch.optim's (form
     * "pytorch") adds epsilon inside the max, `u = max(beta2 * u, |g| + epsilon)`, and divides
     * by `(1 - beta1^t) * u`.
     */
    export class Adamax extends Optimizer {
        constructor(options?: AdamaxOptions);
        readonly beta1: number;
        readonly beta2: number;
        readonly epsilon: number;
    }

    export interface NadamOptions extends OptimizerOptions {
        /** The momentum it warms up to, at least 0 and below 1. Default: 0.9. */
        beta1?: number;
        /** Decay of the squared-gradient average, at least 0 and below 1. Default: 0.999. */
        beta2?: number;
        /** Default: 1e-7 (form "pytorch": 1e-8). */
        epsilon?: number;
        /**
         * How fast the momentum warms up, `beta1 * (1 - 0.5 * 0.96^(t * momentumDecay))`
         * (torch.optim's `momentum_decay`), above 0. Default: 1, Keras's warmup (form
         * "pytorch": 0.004, 250 times slower).
         */
        momentumDecay?: number;
    }

    /**
     * Nadam (Dozat 2016), as Keras's and torch.optim's NAdam: Adam with Nesterov's momentum,
     * whose momentum warms up as `beta1 * (1 - 0.5 * 0.96^(t * momentumDecay))`. It keeps the
     * product of the momenta so far in a float64 variable, "optimizer/momentumProduct", beside
     * the count of updates.
     */
    export class Nadam extends Optimizer {
        constructor(options?: NadamOptions);
        readonly beta1: number;
        readonly beta2: number;
        readonly epsilon: number;
        readonly momentumDecay: number;
    }

    export interface LionOptions extends OptimizerOptions {
        /** The momentum's share in a step's direction, from 0 to 1. Default: 0.9. */
        beta1?: number;
        /** Decay of the momentum, from 0 to 1. Default: 0.99. */
        beta2?: number;
    }

    /**
     * Lion (Chen et al. 2023), as Keras's: `w -= learningRate * sign(beta1 * m + (1 - beta1) *
     * g)`, then `m = beta2 * m + (1 - beta2) * g`. Every step moves each weight by the whole
     * learning rate, so it wants one 3 to 10 times smaller than Adam's, and a larger weight
     * decay. It keeps one slot per variable, Adam two. It has no form "pytorch", since
     * torch.optim has no Lion.
     */
    export class Lion extends Optimizer {
        constructor(options?: LionOptions);
        readonly beta1: number;
        readonly beta2: number;
    }

    /**
     * Learning-rate schedules, Keras's, with its options in camelCase: an optimizer takes one as
     * its `learningRate`, and a model file keeps a built-in one with its optimizer. Each gives
     * the rate of a step, 0 for the first (as Keras's `iterations`), in doubles on the host, and
     * refuses an option it does not have or out of range with a TypeError.
     */
    export namespace schedules {
        /** The base class: a schedule of one's own implements `rateAt()`; a model file does not keep it. */
        export class LearningRateSchedule {
            constructor(options?: object);
            /** The learning rate of a step (0 for the first), a non-negative number. */
            rateAt(step: number): number;
        }

        export interface ExponentialDecayOptions {
            initialLearningRate: number;
            decaySteps: number;
            decayRate: number;
            /** Decay at the end of each period only. Default: false. */
            staircase?: boolean;
        }

        /** initialLearningRate · decayRate^(step / decaySteps), the exponent whole with staircase. */
        export class ExponentialDecay extends LearningRateSchedule {
            constructor(options: ExponentialDecayOptions);
        }

        /** initialLearningRate / (1 + decayRate · step / decaySteps), the quotient whole with staircase. */
        export class InverseTimeDecay extends LearningRateSchedule {
            constructor(options: ExponentialDecayOptions);
        }

        export interface PiecewiseConstantDecayOptions {
            /** Steps, in increasing order. */
            boundaries: number[];
            /** One more rate than there are boundaries. */
            values: number[];
        }

        /**
         * values[0] up to and including step boundaries[0], values[1] after it up to
         * boundaries[1], and so on; the last value after the last boundary.
         */
        export class PiecewiseConstantDecay extends LearningRateSchedule {
            constructor(options: PiecewiseConstantDecayOptions);
        }

        export interface PolynomialDecayOptions {
            initialLearningRate: number;
            decaySteps: number;
            /** Default: 0.0001. */
            endLearningRate?: number;
            /** Default: 1, a line. */
            power?: number;
            /** Start again past decaySteps, over the first multiple of it the step does not pass. Default: false. */
            cycle?: boolean;
        }

        /**
         * (initial − end) · (1 − step / decaySteps)^power + end, then endLearningRate; or again
         * from the top in longer periods, with cycle.
         */
        export class PolynomialDecay extends LearningRateSchedule {
            constructor(options: PolynomialDecayOptions);
        }

        export interface CosineDecayOptions {
            initialLearningRate: number;
            decaySteps: number;
            /** Where the cosine ends, as a share of the rate it starts from. Default: 0. */
            alpha?: number;
            /** With a warmup: the rate it rises to in a line, from initialLearningRate. Default: none. */
            warmupTarget?: number;
            /** The steps of the warmup; with any, `warmupTarget` must be given. Default: 0. */
            warmupSteps?: number;
        }

        /**
         * Half a cosine from initialLearningRate (or after a warmup, from warmupTarget) down to
         * alpha of it in decaySteps steps, then that.
         */
        export class CosineDecay extends LearningRateSchedule {
            constructor(options: CosineDecayOptions);
        }

        export interface CosineDecayRestartsOptions {
            initialLearningRate: number;
            firstDecaySteps: number;
            /** How much longer each period is than the one before, at least 1. Default: 2. */
            tMul?: number;
            /** How much lower each period's cosine is than the one before. Default: 1. */
            mMul?: number;
            /** Where each cosine ends, as a share of initialLearningRate. Default: 0. */
            alpha?: number;
        }

        /**
         * CosineDecay started again at the end of each period (SGDR, Loshchilov & Hutter 2017),
         * the periods tMul times as long and the cosines mMul times as high as the ones before,
         * all down to alpha · initialLearningRate.
         */
        export class CosineDecayRestarts extends LearningRateSchedule {
            constructor(options: CosineDecayRestartsOptions);
        }
    }
}
