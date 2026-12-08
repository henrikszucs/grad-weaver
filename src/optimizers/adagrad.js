// Adagrad, as Keras's: steps divided by the root of the sum of all squared gradients so far, which
// is kept in a variable of the graph, so that a checkpoint saves it.

import { requireNumber } from "./numbers.js";
import { Optimizer } from "./optimizer.js";

/**
 * Adagrad (Duchi, Hazan & Singer 2011): a <- a + g², and w <- w - learningRate * g / √(a +
 * epsilon), the sum a starting at initialAccumulatorValue. Each weight's steps shrink as its
 * gradients add up, the more the larger they were.
 */
export class Adagrad extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "adagrad";
    static className = "Adagrad";
    static options = ["initialAccumulatorValue", "epsilon"];

    /**
     * @param options the optimizer options, and
     * - initialAccumulatorValue: where the sum of squared gradients starts. Default 0.1.
     * - epsilon: keeps the division stable. Default 1e-7.
     */
    constructor(options = {}) {
        super(options);
        const { initialAccumulatorValue = 0.1, epsilon = 1e-7 } = options;
        this.initialAccumulatorValue = requireNumber("initialAccumulatorValue", initialAccumulatorValue, (start) => start >= 0, "a non-negative number");
        this.epsilon = requireNumber("epsilon", epsilon, (positive) => positive > 0, "a positive number");
    }

    settings() {
        return { ...super.settings(), "initialAccumulatorValue": this.initialAccumulatorValue, "epsilon": this.epsilon };
    }

    apply(graph, ops, updates, learningRate) {
        const { initialAccumulatorValue, epsilon } = this;
        this.updateEach(graph, ops, updates, learningRate, ({ gradient, slot, scalar }) => {
            const a = slot("a", initialAccumulatorValue);
            const sum = ops.add(ops.read(a), ops.mul(gradient, gradient));
            ops.assign(a, sum);
            const step = ops.div(ops.mul(gradient, scalar(learningRate)), ops.sqrt(ops.add(sum, epsilon)));
            return (weight) => ops.sub(weight, step);
        });
    }
}
