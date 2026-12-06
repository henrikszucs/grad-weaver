// Optimizer: the base class of all optimizers. An optimizer's update rule is written in ops, so
// a whole training step (forward, loss, backward, update) is one graph.

import { requireClassOptions } from "../core/options.js";

// An option that must be a finite number; `allowed` says which, for the message.
export function requireNumber(name, value, fits, allowed) {
    if (typeof value !== "number" || !Number.isFinite(value) || !fits(value)) {
        throw new TypeError(`"${name}" must be ${allowed}.`);
    }
    return value;
}

export class Optimizer {
    static className = "Optimizer";
    static options = ["learningRate", "clipNorm"];

    /**
     * @param options
     * - learningRate: a number, or a function of the step number (starting at 0). Default 0.001.
     *                 It is evaluated on the host and fed into the step.
     * - clipNorm:     scale all gradients down when their combined norm exceeds this. Default: off.
     */
    constructor(options = {}) {
        requireClassOptions(options, new.target, "Optimizer options", "optimizers");
        const { learningRate = 0.001, clipNorm } = options;
        if (typeof learningRate !== "function") {
            requireNumber("learningRate", learningRate, (rate) => rate >= 0, "a non-negative number or a function of the step");
        }
        if (clipNorm !== undefined) {
            requireNumber("clipNorm", clipNorm, (norm) => norm > 0, "a positive number");
        }
        this.learningRate = learningRate;
        this.clipNorm = clipNorm;
    }

    // The options this optimizer was created with, for saving (see optimizerSettings()).
    // Subclasses add their own.
    settings() {
        return { "learningRate": this.learningRate, ...(this.clipNorm === undefined ? {} : { "clipNorm": this.clipNorm }) };
    }

    // The learning rate for a step (0 for the first one).
    learningRateAt(step) {
        const rate = typeof this.learningRate === "function" ? this.learningRate(step) : this.learningRate;
        if (typeof rate !== "number" || !(rate >= 0) || !Number.isFinite(rate)) {
            throw new RangeError(`The learning rate for step ${step} is ${rate}; it must be a non-negative number.`);
        }
        return rate;
    }

    // Scales the gradients down together if their combined (global) norm exceeds clipNorm.
    clip(ops, gradients) {
        if (this.clipNorm === undefined || gradients.length === 0) {
            return gradients;
        }
        let sum = null;
        for (const gradient of gradients) {
            const squares = ops.cast(ops.reduceSum(ops.mul(gradient, gradient)), "float32");
            sum = sum ? ops.add(sum, squares) : squares;
        }
        const norm = ops.sqrt(sum);
        const scale = ops.select(ops.greater(norm, this.clipNorm), ops.div(this.clipNorm, norm), 1);
        return gradients.map((gradient) => ops.mul(gradient, scale));
    }

    /**
     * Emits the ops of one update: an ops.assign() for every variable, and for the optimizer's
     * own state. Subclasses implement this.
     * - graph, ops:   where to emit, and where to declare state variables
     * - updates:      [{ variable, gradient }] for every trained variable
     * - learningRate: a float64 scalar value of the graph; cast it to the dtype you calculate in
     */
    apply(graph, ops, updates, learningRate) {
        throw new Error("An optimizer must implement apply(graph, ops, updates, learningRate).");
    }
}
