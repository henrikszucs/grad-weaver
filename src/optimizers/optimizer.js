// Optimizer: the base class of all optimizers. An optimizer's update rule is written in ops, so
// a whole training step (forward, loss, backward, update) is one graph.

export class Optimizer {
    /**
     * @param options
     * - learningRate: a number, or a function of the step number (starting at 0). Default 0.001.
     *                 It is evaluated on the host and fed into the step.
     * - clipNorm:     scale all gradients down when their combined norm exceeds this. Default: off.
     */
    constructor(options = {}) {
        if (options === null || typeof options !== "object") {
            throw new TypeError("Optimizer options must be an object.");
        }
        const { learningRate = 0.001, clipNorm } = options;
        if (typeof learningRate !== "function" && !(learningRate >= 0)) {
            throw new TypeError("\"learningRate\" must be a non-negative number or a function of the step.");
        }
        if (clipNorm !== undefined && !(clipNorm > 0)) {
            throw new TypeError("\"clipNorm\" must be a positive number.");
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
        if (!(rate >= 0) || !Number.isFinite(rate)) {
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
