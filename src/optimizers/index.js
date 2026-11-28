// Public gw.optimizers. An optimizer's update rule is written in ops, so a whole training step
// (forward, loss, backward, update) is one graph.

import { getDType } from "../core/dtype.js";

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

/**
 * Adam (Kingma & Ba 2015): each variable gets its own step size, from running averages of its
 * gradient (m) and of its squared gradient (v).
 */
export class Adam extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "adam";

    /**
     * @param options the optimizer options, and
     * - beta1:   decay of the gradient average. Default 0.9.
     * - beta2:   decay of the squared-gradient average. Default 0.999.
     * - epsilon: keeps the division stable. Default 1e-7.
     */
    constructor(options = {}) {
        super(options);
        const { beta1 = 0.9, beta2 = 0.999, epsilon = 1e-7 } = options;
        for (const [name, value] of [["beta1", beta1], ["beta2", beta2]]) {
            if (!(value >= 0 && value < 1)) {
                throw new TypeError(`"${name}" must be at least 0 and below 1.`);
            }
        }
        if (!(epsilon > 0)) {
            throw new TypeError("\"epsilon\" must be a positive number.");
        }
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
    }

    settings() {
        return { ...super.settings(), "beta1": this.beta1, "beta2": this.beta2, "epsilon": this.epsilon };
    }

    apply(graph, ops, updates, learningRate) {
        const { beta1, beta2, epsilon } = this;

        // The number of updates so far, kept in the graph so that a saved model can resume.
        const step = graph.addVariable("optimizer/step", [], { "dtype": "int32", "trainable": false });
        const count = ops.add(ops.read(step), 1);
        ops.assign(step, count);

        // The averages start at zero, which biases them towards zero in the first steps.
        // Dividing by (1 - beta^t) corrects that. beta^t is computed as exp(t * log(beta)), in
        // float64: these few scalars cost nothing, and 1 - beta^t loses digits in float32.
        const t = ops.cast(count, "float64");
        const correction1 = beta1 > 0 ? ops.sub(1, ops.exp(ops.mul(t, Math.log(beta1)))) : ops.constant(1, [], "float64");
        const correction2 = beta2 > 0 ? ops.sub(1, ops.exp(ops.mul(t, Math.log(beta2)))) : ops.constant(1, [], "float64");

        for (const { variable, gradient } of updates) {
            // The averages are kept in float32 at least. In a narrower float (float16) the
            // squared gradients underflow to zero, and the update becomes far too large.
            const state = getDType(gradient.dtype).bits < 32 ? "float32" : gradient.dtype;
            const options = { "dtype": state, "trainable": false };
            const m = graph.addVariable(`optimizer/${variable.name}/m`, variable.shape, options);
            const v = graph.addVariable(`optimizer/${variable.name}/v`, variable.shape, options);
            const g = gradient.dtype === state ? gradient : ops.cast(gradient, state);

            const average = ops.add(ops.mul(ops.read(m), beta1), ops.mul(g, 1 - beta1));
            const averageOfSquares = ops.add(ops.mul(ops.read(v), beta2), ops.mul(ops.mul(g, g), 1 - beta2));
            ops.assign(m, average);
            ops.assign(v, averageOfSquares);

            const change = ops.div(
                ops.mul(ops.div(average, ops.cast(correction1, state)), ops.cast(learningRate, state)),
                ops.add(ops.sqrt(ops.div(averageOfSquares, ops.cast(correction2, state))), epsilon)
            );
            // The weight is updated in the dtype of the averages, then stored as it is kept. Here
            // a read gives what is kept: for a narrow variable with master weights, its float32
            // master, so that small updates add up instead of being rounded away.
            const current = ops.read(variable);
            const updated = ops.sub(current.dtype === state ? current : ops.cast(current, state), change);
            ops.assign(variable, updated.dtype === current.dtype ? updated : ops.cast(updated, current.dtype));
        }
    }
}

// --- Saving -----------------------------------------------------------------------------------

// The built-in optimizers, by the name a saved model gives them.
const BUILT_IN = new Map([[Adam.typeName, Adam]]);

/**
 * What a saved model records about its optimizer, so that loading creates it again: the type
 * name and options of a built-in optimizer, or null if it cannot be created from data: a class
 * of the user's own (even a subclass of a built-in one), or a learning rate given as a
 * function. A model loaded without an optimizer can then only train if it is given one.
 */
export function optimizerSettings(optimizer) {
    const type = optimizer?.constructor;
    if (!type || !Object.hasOwn(type, "typeName") || BUILT_IN.get(type.typeName) !== type || typeof optimizer.learningRate !== "number") {
        return null;
    }
    return { "type": type.typeName, ...optimizer.settings() };
}

// The optimizer that optimizerSettings() describes, or null for null. The settings come from a
// file, so they are checked as the optimizer's own options are.
export function optimizerFromSettings(settings) {
    if (settings === null || settings === undefined) {
        return null;
    }
    const type = BUILT_IN.get(settings.type);
    if (!type) {
        throw new TypeError(`The model file names an optimizer of unknown type "${String(settings.type)}".`);
    }
    const options = { ...settings };
    delete options.type;
    return new type(options);
}
