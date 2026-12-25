// RMSprop, as Keras's or as torch.optim.RMSprop's (form "pytorch"): steps divided by a running
// average of the squared gradients, centered and with momentum as options. Its averages and
// velocity are variables of the graph, so that a checkpoint saves them.

import { requireBoolean, requireDecay, requirePositive, requireShare } from "./numbers.js";
import { Optimizer, runningAverage, runningAverageOfSquares } from "./optimizer.js";

/**
 * RMSprop (Hinton's lecture notes, 2012): v <- rho * v + (1 - rho) * g², and w <- w -
 * learningRate * g / √(v + epsilon). Centered, the variance takes v's place: with the gradient's
 * average a <- rho * a + (1 - rho) * g, √(v - a² + epsilon). With momentum, the steps go into a
 * velocity m <- momentum * m + step, and w <- w - m. torch.optim.RMSprop's (form "pytorch") adds
 * epsilon outside the square root, d = √v + epsilon, and keeps its buffer without the learning
 * rate, b <- momentum * b + g / d, and w <- w - learningRate * b; its rho (alpha) is 0.99.
 */
export class RMSprop extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "rmsprop";
    static className = "RMSprop";
    static options = ["rho", "momentum", "epsilon", "centered"];
    static pytorchDefaults = { "learningRate": 0.01, "rho": 0.99, "epsilon": 1e-8 };

    /**
     * @param options the optimizer options (learningRate 0.01 in form "pytorch"), and
     * - rho:      decay of the squared-gradient average. Default 0.9 (form "pytorch": 0.99).
     * - momentum: how much of the velocity stays from step to step, from 0 (none: no velocity is
     *             kept) to 1. Default 0.
     * - epsilon:  keeps the division stable. Default 1e-7 (form "pytorch": 1e-8).
     * - centered: divide by the gradient's variance rather than its mean square. Default false.
     */
    constructor(options = {}) {
        super(options);
        const { rho = this.defaultOf("rho", 0.9), momentum = 0, epsilon = this.defaultOf("epsilon", 1e-7), centered = false } = options;
        this.rho = requireDecay("rho", rho);
        this.momentum = requireShare("momentum", momentum);
        this.epsilon = requirePositive("epsilon", epsilon);
        this.centered = requireBoolean("centered", centered);
    }

    settings() {
        return { ...super.settings(), "rho": this.rho, "momentum": this.momentum, "epsilon": this.epsilon, "centered": this.centered };
    }

    apply(graph, ops, updates, learningRate) {
        const { rho, momentum, epsilon, centered } = this;
        const pytorch = this.form === "pytorch";
        this.updateEach(graph, ops, updates, learningRate, ({ gradient, slot, scalar }) => {
            const v = slot("v");
            const averageOfSquares = runningAverageOfSquares(ops, ops.read(v), gradient, rho);
            ops.assign(v, averageOfSquares);
            let spread = averageOfSquares;
            if (centered) {
                const a = slot("a");
                const average = runningAverage(ops, ops.read(a), gradient, rho);
                ops.assign(a, average);
                // At least 0: for a gradient that stays the same the two are equal, and their
                // difference as rounded may be below 0, whose root is NaN (Keras has no such guard).
                spread = ops.maximum(ops.sub(averageOfSquares, ops.mul(average, average)), 0);
            }
            if (pytorch) {
                const scaled = ops.div(gradient, ops.add(ops.sqrt(spread), epsilon));
                if (momentum === 0) {
                    return (weight) => ops.sub(weight, ops.mul(scaled, scalar(learningRate)));
                }
                const b = slot("b");
                const buffer = ops.add(ops.mul(ops.read(b), momentum), scaled);
                ops.assign(b, buffer);
                return (weight) => ops.sub(weight, ops.mul(buffer, scalar(learningRate)));
            }
            const step = ops.div(ops.mul(gradient, scalar(learningRate)), ops.sqrt(ops.add(spread, epsilon)));
            if (momentum === 0) {
                return (weight) => ops.sub(weight, step);
            }
            const m = slot("m");
            const velocity = ops.add(ops.mul(ops.read(m), momentum), step);
            ops.assign(m, velocity);
            return (weight) => ops.sub(weight, velocity);
        });
    }
}
