// Lion, as Keras's: steps of the same size for every weight, in the direction of the sign of an
// interpolation between the momentum and the gradient. Its momentum is a variable of the graph,
// so that a checkpoint saves it. It has no form "pytorch", since torch.optim has no Lion.

import { requireShare } from "./numbers.js";
import { Optimizer, runningAverage } from "./optimizer.js";

/**
 * Lion (Chen et al. 2023, "Symbolic Discovery of Optimization Algorithms"): w <- w - learningRate *
 * sign(beta1 * m + (1 - beta1) * g), then m <- beta2 * m + (1 - beta2) * g. Every step moves each
 * weight by the whole learning rate, so it wants a smaller one than Adam (3 to 10 times, the paper
 * finds), and a larger weight decay.
 */
export class Lion extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "lion";
    static className = "Lion";
    static options = ["beta1", "beta2"];

    /**
     * @param options the optimizer options, and
     * - beta1: the momentum's share in a step's direction, from 0 to 1. Default 0.9.
     * - beta2: decay of the momentum, from 0 to 1. Default 0.99.
     */
    constructor(options = {}) {
        super(options);
        if (this.form === "pytorch") {
            throw new TypeError("Lion has no form \"pytorch\": torch.optim has no Lion.");
        }
        const { beta1 = 0.9, beta2 = 0.99 } = options;
        this.beta1 = requireShare("beta1", beta1);
        this.beta2 = requireShare("beta2", beta2);
    }

    settings() {
        return { ...super.settings(), "beta1": this.beta1, "beta2": this.beta2 };
    }

    apply(graph, ops, updates, learningRate) {
        const { beta1, beta2 } = this;
        this.updateEach(graph, ops, updates, learningRate, ({ gradient, slot, scalar }) => {
            const m = slot("m");
            const momentum = ops.read(m);
            const direction = ops.sign(runningAverage(ops, momentum, gradient, beta1));
            ops.assign(m, runningAverage(ops, momentum, gradient, beta2));
            const change = ops.mul(direction, scalar(learningRate));
            return (weight) => ops.sub(weight, change);
        });
    }
}
