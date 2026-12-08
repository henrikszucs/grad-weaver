// SGD: gradient descent, with momentum and Nesterov's momentum as options, as Keras's. With
// momentum, its velocity is kept in a variable of the graph, so that a checkpoint saves it.

import { requireBoolean, requireNumber } from "./numbers.js";
import { Optimizer } from "./optimizer.js";

/**
 * Stochastic gradient descent: w <- w - learningRate * g. With momentum (Keras's form), a
 * velocity m <- momentum * m - learningRate * g, and w <- w + m; with Nesterov's, w <- w +
 * momentum * m - learningRate * g, from the new m. PyTorch's keeps its velocity without the
 * learning rate, which gives the same steps only while the learning rate stays the same.
 */
export class SGD extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "sgd";
    static className = "SGD";
    static options = ["momentum", "nesterov"];
    static defaultLearningRate = 0.01;

    /**
     * @param options the optimizer options (learningRate 0.01 by default), and
     * - momentum: how much of the velocity stays from step to step, from 0 (none: no velocity is
     *             kept) to 1. Default 0.
     * - nesterov: Nesterov's momentum, which steps from where the velocity leads. Default false.
     */
    constructor(options = {}) {
        super(options);
        const { momentum = 0, nesterov = false } = options;
        this.momentum = requireNumber("momentum", momentum, (share) => share >= 0 && share <= 1, "from 0 to 1");
        this.nesterov = requireBoolean("nesterov", nesterov);
    }

    settings() {
        return { ...super.settings(), "momentum": this.momentum, "nesterov": this.nesterov };
    }

    apply(graph, ops, updates, learningRate) {
        const { momentum, nesterov } = this;
        this.updateEach(graph, ops, updates, learningRate, ({ gradient, slot, scalar }) => {
            const step = ops.mul(gradient, scalar(learningRate));
            if (momentum === 0) {
                return (weight) => ops.sub(weight, step);
            }
            const m = slot("m");
            const velocity = ops.sub(ops.mul(ops.read(m), momentum), step);
            ops.assign(m, velocity);
            const change = nesterov ? ops.sub(ops.mul(velocity, momentum), step) : velocity;
            return (weight) => ops.add(weight, change);
        });
    }
}
