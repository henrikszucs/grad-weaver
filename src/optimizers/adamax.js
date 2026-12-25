// Adamax, as Keras's or as torch.optim.Adamax's (form "pytorch"): Adam with the largest recent
// gradient in place of the root of the squared gradients' average. Its state (the count of updates, the gradients' average and the largest
// gradient per variable) is kept in variables of the graph, so that a checkpoint saves it.

import { requireDecay, requirePositive } from "./numbers.js";
import { oneMinusPower, Optimizer, runningAverage } from "./optimizer.js";

/**
 * Adamax (Kingma & Ba 2015, section 7.1): m <- beta1 * m + (1 - beta1) * g; u <- max(beta2 * u,
 * |g|); w <- w - learningRate * m / ((1 - beta1^t) * (u + epsilon)). u needs no correction for its
 * start at zero. torch.optim.Adamax's (form "pytorch") adds epsilon to |g| inside the max, u <-
 * max(beta2 * u, |g| + epsilon), and w <- w - learningRate * m / ((1 - beta1^t) * u).
 */
export class Adamax extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "adamax";
    static className = "Adamax";
    static options = ["beta1", "beta2", "epsilon"];
    static pytorchDefaults = { "learningRate": 0.002, "epsilon": 1e-8 };

    /**
     * @param options the optimizer options (learningRate 0.002 in form "pytorch"), and
     * - beta1:   decay of the gradient average. Default 0.9.
     * - beta2:   decay of the largest gradient. Default 0.999.
     * - epsilon: keeps the division stable. Default 1e-7 (form "pytorch": 1e-8).
     */
    constructor(options = {}) {
        super(options);
        const { beta1 = 0.9, beta2 = 0.999, epsilon = this.defaultOf("epsilon", 1e-7) } = options;
        this.beta1 = requireDecay("beta1", beta1);
        this.beta2 = requireDecay("beta2", beta2);
        this.epsilon = requirePositive("epsilon", epsilon);
    }

    settings() {
        return { ...super.settings(), "beta1": this.beta1, "beta2": this.beta2, "epsilon": this.epsilon };
    }

    apply(graph, ops, updates, learningRate) {
        const { beta1, beta2, epsilon } = this;
        const pytorch = this.form === "pytorch";
        // The step's share of the learning rate: learningRate / (1 - beta1^t), one float64 scalar.
        const t = this.updateCount(graph, ops);
        const rate = ops.div(learningRate, oneMinusPower(ops, beta1, t));
        this.updateEach(graph, ops, updates, learningRate, ({ gradient, slot, scalar }) => {
            const m = slot("m");
            const u = slot("u");
            const average = runningAverage(ops, ops.read(m), gradient, beta1);
            const largest = ops.maximum(ops.mul(ops.read(u), beta2), pytorch ? ops.add(ops.abs(gradient), epsilon) : ops.abs(gradient));
            ops.assign(m, average);
            ops.assign(u, largest);
            const change = ops.div(ops.mul(average, scalar(rate)), pytorch ? largest : ops.add(largest, epsilon));
            return (weight) => ops.sub(weight, change);
        });
    }
}
