// Optimizer: the base class of all optimizers. An optimizer's update rule is written in ops, so
// a whole training step (forward, loss, backward, update) is one graph. The base holds what every
// update shares: the learning rate (a number, a function or a schedule), clipping, weight decay,
// how many batches make an update (model/build/accumulate.js), the count of updates, the form
// (Keras's rules and defaults, or torch.optim's) and the shape of each variable's update
// (updateEach()), so that a built-in optimizer writes only its rule.

import { inDType } from "../activations/shared.js";
import { getDType } from "../core/dtype/index.js";
import { requireClassOptions } from "../core/options.js";
import { Constant } from "../initializers/index.js";
import { checkLossScale, lossScaleSettings } from "./loss-scale.js";
import { requireNumber, requirePositive } from "./numbers.js";
import { LearningRateSchedule, scheduleSettings } from "./schedules/index.js";

// 1 − base^t for a float64 scalar t of the graph (a count of updates, at least 1), in float64,
// as 1 − exp(t · log(base)): these few scalars cost nothing, and 1 − base^t loses digits in
// float32. 1 for a base of 0.
export function oneMinusPower(ops, base, t) {
    return base > 0 ? ops.sub(1, ops.exp(ops.mul(t, Math.log(base)))) : ops.constant(1, [], "float64");
}

// A running average one step on, beta · average + (1 − beta) · value, from `average`, the value
// of its state; the rule assigns it.
export const runningAverage = (ops, average, value, beta) => ops.add(ops.mul(average, beta), ops.mul(value, 1 - beta));

// The same of value², whose square comes after the average is scaled, as in every rule's graph.
export const runningAverageOfSquares = (ops, average, value, beta) => ops.add(ops.mul(average, beta), ops.mul(ops.mul(value, value), 1 - beta));

export class Optimizer {
    static className = "Optimizer";
    static options = ["learningRate", "clipNorm", "clipValue", "weightDecay", "excludeFromWeightDecay", "accumulationSteps", "ema", "form", "lossScale"];
    // The learning rate and the weight decay of an optimizer of this class when none is given
    // (SGD's learning rate is 0.01, AdamW's weight decay 0.004).
    static defaultLearningRate = 0.001;
    static defaultWeightDecay = 0;
    // The defaults of form "pytorch" where torch.optim's class of the same name differs from
    // Keras's (defaultOf()), as torch 2.14.1 has them.
    static pytorchDefaults = {};
    // Whether form "pytorch" decays the weights apart from the gradient, as torch.optim.AdamW does,
    // rather than adding weightDecay * w to the gradient, as its other classes do.
    static pytorchDecoupled = false;

    /**
     * @param options
     * - learningRate: a number, a schedule (gw.optimizers.schedules), or a function of the step
     *                 number (starting at 0). Default 0.001 (SGD: 0.01). It is evaluated on the
     *                 host and fed into the step.
     * - clipNorm:     scale all gradients down when their combined norm exceeds this. Default: off.
     * - clipValue:    clip each value of each gradient to [-clipValue, clipValue], before clipNorm.
     *                 Default: off.
     * - weightDecay:  decoupled weight decay: each step first takes w <- w - learningRate *
     *                 weightDecay * w. Default 0 (AdamW: 0.004).
     * - excludeFromWeightDecay: parts of variable names; a variable whose name holds one is not
     *                 decayed. Default: none.
     * - accumulationSteps: the number of batches whose gradients are added up for one update, as
     *                 one batch that many times as large. Default 1.
     * - ema:          { decay }: keep a running average of every weight it trains (an exponential
     *                 moving average, model/build/average.js), each update moving it by 1 - decay
     *                 towards the new weight. Default: none.
     * - form:         "keras", the rules and defaults of Keras's optimizer of the same name, or
     *                 "pytorch", those of torch.optim's class: its weight decay added to the
     *                 gradient (but AdamW's), its defaults (pytorchDefaults) and the rule of each
     *                 class where it differs. Default "keras".
     * - lossScale:    loss scaling for float16 gradients, as PyTorch's GradScaler (loss-scale.js):
     *                 "auto" (dynamic where the training pass calculates in float16), "dynamic",
     *                 a number (a fixed scale), false, or { initial, growthFactor, backoffFactor,
     *                 growthInterval }. Default "auto".
     */
    constructor(options = {}) {
        requireClassOptions(options, new.target, "Optimizer options", "optimizers");
        const { form = "keras" } = options;
        if (form !== "keras" && form !== "pytorch") {
            throw new TypeError("\"form\" must be \"keras\" (Keras's rules and defaults) or \"pytorch\" (torch.optim's).");
        }
        this.form = form;
        const { learningRate = this.defaultOf("learningRate", new.target.defaultLearningRate), clipNorm, clipValue, weightDecay = this.defaultOf("weightDecay", new.target.defaultWeightDecay), excludeFromWeightDecay = [], accumulationSteps = 1, ema = null } = options;
        if (typeof learningRate !== "function" && !(learningRate instanceof LearningRateSchedule)) {
            requireNumber("learningRate", learningRate, (rate) => rate >= 0, "a non-negative number, a schedule or a function of the step");
        }
        for (const [name, value] of [["clipNorm", clipNorm], ["clipValue", clipValue]]) {
            if (value !== undefined) {
                requirePositive(name, value);
            }
        }
        requireNumber("weightDecay", weightDecay, (decay) => decay >= 0, "a non-negative finite number");
        if (!Array.isArray(excludeFromWeightDecay) || !excludeFromWeightDecay.every((part) => typeof part === "string" && part !== "")) {
            throw new TypeError("\"excludeFromWeightDecay\" must be an array of non-empty strings, parts of variable names.");
        }
        requireNumber("accumulationSteps", accumulationSteps, (count) => Number.isInteger(count) && count >= 1, "a positive integer");
        if (ema !== null) {
            if (typeof ema !== "object" || Object.keys(ema).some((key) => key !== "decay")) {
                throw new TypeError("\"ema\" must be { decay }, e.g. { \"decay\": 0.999 }.");
            }
            requireNumber("ema.decay", ema.decay, (decay) => decay >= 0 && decay < 1, "a number from 0 up to, not including, 1");
        }
        this.ema = ema === null ? null : { "decay": ema.decay };
        this.learningRate = learningRate;
        this.accumulationSteps = accumulationSteps;
        this.clipNorm = clipNorm;
        this.clipValue = clipValue;
        this.weightDecay = weightDecay;
        this.excludeFromWeightDecay = [...excludeFromWeightDecay];
        this.lossScale = checkLossScale(options.lossScale === undefined ? "auto" : options.lossScale);
    }

    // The default of option `name` in this optimizer's form: torch.optim's in form "pytorch",
    // where the class's pytorchDefaults has one, else `keras`, Keras's.
    defaultOf(name, keras) {
        const pytorch = this.form === "pytorch" ? this.constructor.pytorchDefaults : {};
        return Object.hasOwn(pytorch, name) ? pytorch[name] : keras;
    }

    // An option of form "pytorch" alone, one of torch.optim's that Keras's optimizer lacks: its
    // value, or undefined; refused by name in form "keras".
    pytorchOption(options, name) {
        if (options[name] !== undefined && this.form !== "pytorch") {
            throw new TypeError(`"${name}" is an option of form "pytorch" (torch.optim's), which ${this.constructor.className} of form "keras" does not take.`);
        }
        return options[name];
    }

    // The options this optimizer was created with, for saving (see optimizerSettings()): those
    // left at their defaults are left out, but the weight decay of a class whose default is not 0.
    // Subclasses add their own.
    settings() {
        const { learningRate, clipNorm, clipValue, weightDecay, excludeFromWeightDecay, accumulationSteps, ema, form } = this;
        return {
            ...(form === "keras" ? {} : { form }),
            ...(ema === null ? {} : { "ema": { ...ema } }),
            "learningRate": learningRate instanceof LearningRateSchedule ? scheduleSettings(learningRate) : learningRate,
            ...(clipNorm === undefined ? {} : { clipNorm }),
            ...(clipValue === undefined ? {} : { clipValue }),
            ...(weightDecay === 0 && this.defaultOf("weightDecay", this.constructor.defaultWeightDecay) === 0 ? {} : { weightDecay }),
            ...(excludeFromWeightDecay.length === 0 ? {} : { "excludeFromWeightDecay": [...excludeFromWeightDecay] }),
            ...(accumulationSteps === 1 ? {} : { accumulationSteps }),
            ...lossScaleSettings(this.lossScale)
        };
    }

    // The learning rate for a step (0 for the first one): an update of the weights, which takes
    // `accumulationSteps` batches.
    learningRateAt(step) {
        const { learningRate } = this;
        const rate = learningRate instanceof LearningRateSchedule ? learningRate.rateAt(step) : (typeof learningRate === "function" ? learningRate(step) : learningRate);
        if (typeof rate !== "number" || !(rate >= 0) || !Number.isFinite(rate)) {
            throw new RangeError(`The learning rate for step ${step} is ${rate}; it must be a non-negative number.`);
        }
        return rate;
    }

    // Clips each value of each gradient to [-clipValue, clipValue], keeping its dtype; then
    // scales the gradients down together if their combined (global) norm exceeds clipNorm.
    clip(ops, gradients) {
        const { clipValue, clipNorm } = this;
        const clipped = clipValue === undefined ? gradients : gradients.map((gradient) => inDType(ops, ops.clip(gradient, -clipValue, clipValue), gradient.dtype));
        if (clipNorm === undefined || clipped.length === 0) {
            return clipped;
        }
        let sum = null;
        for (const gradient of clipped) {
            const squares = ops.cast(ops.reduceSum(ops.mul(gradient, gradient)), "float32");
            sum = sum ? ops.add(sum, squares) : squares;
        }
        const norm = ops.sqrt(sum);
        const scale = ops.select(ops.greater(norm, clipNorm), ops.div(clipNorm, norm), 1);
        return clipped.map((gradient) => ops.mul(gradient, scale));
    }

    /**
     * Emits the ops of one update: an ops.assign() for every variable, and for the optimizer's
     * own state. Subclasses implement this, the built-in ones with updateEach().
     * - graph, ops:   where to emit, and where to declare state variables
     * - updates:      [{ variable, gradient }] for every trained variable
     * - learningRate: a float64 scalar value of the graph; cast it to the dtype you calculate in
     */
    apply(graph, ops, updates, learningRate) {
        throw new Error("An optimizer must implement apply(graph, ops, updates, learningRate).");
    }

    // The number of updates so far, this one included, as a float64 scalar of the graph. It is
    // counted in the variable "optimizer/step", so that a saved model resumes where it stopped.
    updateCount(graph, ops) {
        const step = graph.addVariable("optimizer/step", [], { "dtype": "int32", "trainable": false });
        const count = ops.add(ops.read(step), 1);
        ops.assign(step, count);
        return ops.cast(count, "float64");
    }

    /**
     * Emits each variable's update in the shape every built-in optimizer shares, around its rule.
     * The update is calculated in `dtype`, the gradient's, but float32 at least: in a narrower
     * float (float16) squared gradients underflow to zero. The rule updates the optimizer's state
     * from the gradient; then the weight is read (for a variable with master weights its float32
     * master, so that small updates add up instead of being rounded away), decayed (decayed()),
     * changed by the rule and assigned in the dtype it is kept in. In form "pytorch" (but
     * AdamW's, pytorchDecoupled), the weight is read first and the decay is added to the gradient
     * the rule takes, g + weightDecay * w, as torch.optim's classes do; the weight is not decayed.
     *
     * rule({ variable, gradient, dtype, slot, scalar }) emits the update of the state and returns
     * (weight) => the new weight, both in `dtype`:
     * - gradient:     the gradient in `dtype`
     * - slot(name, start = 0): a variable of the state, "optimizer/<variable>/<name>", of the
     *                 variable's shape, in `dtype`, starting at `start` (from the initializer
     *                 Constant, so that the graph holds one number and not an array of its size)
     * - scalar(value): a float64 scalar of the graph (the learning rate, a coefficient of the
     *                 step) cast to `dtype`
     */
    updateEach(graph, ops, updates, learningRate, rule) {
        const coupled = this.form === "pytorch" && !this.constructor.pytorchDecoupled;
        for (const { variable, gradient } of updates) {
            const dtype = getDType(gradient.dtype).bits < 32 ? "float32" : gradient.dtype;
            const slot = (name, start = 0) => graph.addVariable(`optimizer/${variable.name}/${name}`, variable.shape, { dtype, "trainable": false, "initializer": start === 0 ? null : new Constant({ "value": start }) });
            const scalar = (value) => ops.cast(value, dtype);
            const given = inDType(ops, gradient, dtype);
            if (coupled) {
                const current = ops.read(variable);
                const weight = inDType(ops, current, dtype);
                const decayed = this.decays(variable) ? ops.add(given, ops.mul(weight, this.weightDecay)) : given;
                const change = rule({ variable, "gradient": decayed, dtype, slot, scalar });
                ops.assign(variable, inDType(ops, change(weight), current.dtype));
                continue;
            }
            const change = rule({ variable, "gradient": given, dtype, slot, scalar });
            const current = ops.read(variable);
            const updated = change(this.decayed(ops, variable, inDType(ops, current, dtype), learningRate));
            ops.assign(variable, inDType(ops, updated, current.dtype));
        }
    }

    // Whether `variable` decays: there is a decay, and its name holds no part of
    // excludeFromWeightDecay.
    decays(variable) {
        return this.weightDecay !== 0 && !this.excludeFromWeightDecay.some((part) => variable.name.includes(part));
    }

    // The weight that a rule's change applies to, decayed: w - learningRate * weightDecay * w,
    // unless there is no decay or the variable's name holds a part of excludeFromWeightDecay.
    // `weight` is in the dtype of the update; the factor is one scalar, calculated in float64 as
    // the step's other coefficients are, and rounded once. Without a decay nothing is emitted.
    decayed(ops, variable, weight, learningRate) {
        if (!this.decays(variable)) {
            return weight;
        }
        const factor = inDType(ops, ops.mul(learningRate, this.weightDecay), weight.dtype);
        return ops.sub(weight, ops.mul(weight, factor));
    }
}
