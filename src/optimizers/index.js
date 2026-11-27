// Public gw.optimizers. An optimizer's update rule is written in ops, so a whole training step
// (forward, loss, backward, update) is one graph.

export class Optimizer {
    /**
     * @param options
     * - learningRate: a number, or a function of the step number (starting at 0). Default 0.001.
     *                 It is evaluated on the host and fed into the step.
     * - clipNorm:     scale all gradients down when their combined norm exceeds this. Default: off.
     */
    constructor(options = {}) {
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
     * - learningRate: a scalar value of the graph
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

    apply(graph, ops, updates, learningRate) {
        const { beta1, beta2, epsilon } = this;

        // The number of updates so far, kept in the graph so that a saved model can resume.
        const step = graph.addVariable("optimizer/step", [], { "dtype": "int32", "trainable": false });
        const count = ops.add(ops.read(step), 1);
        ops.assign(step, count);

        // The averages start at zero, which biases them towards zero in the first steps.
        // Dividing by (1 - beta^t) corrects that. beta^t is computed as exp(t * log(beta)).
        const t = ops.cast(count, "float32");
        const correction1 = beta1 > 0 ? ops.sub(1, ops.exp(ops.mul(t, Math.log(beta1)))) : 1;
        const correction2 = beta2 > 0 ? ops.sub(1, ops.exp(ops.mul(t, Math.log(beta2)))) : 1;

        for (const { variable, gradient } of updates) {
            const options = { "dtype": gradient.dtype, "trainable": false };
            const m = graph.addVariable(`optimizer/${variable.name}/m`, variable.shape, options);
            const v = graph.addVariable(`optimizer/${variable.name}/v`, variable.shape, options);

            const average = ops.add(ops.mul(ops.read(m), beta1), ops.mul(gradient, 1 - beta1));
            const averageOfSquares = ops.add(ops.mul(ops.read(v), beta2), ops.mul(ops.mul(gradient, gradient), 1 - beta2));
            ops.assign(m, average);
            ops.assign(v, averageOfSquares);

            const change = ops.div(
                ops.mul(ops.div(average, correction1), learningRate),
                ops.add(ops.sqrt(ops.div(averageOfSquares, correction2)), epsilon)
            );
            const updated = ops.sub(ops.read(variable), change);
            ops.assign(variable, updated.dtype === variable.dtype ? updated : ops.cast(updated, variable.dtype));
        }
    }
}
