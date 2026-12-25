// Adagrad, as Keras's or as torch.optim.Adagrad's (form "pytorch"): steps divided by the root of
// the sum of all squared gradients so far, which is kept in a variable of the graph, so that a
// checkpoint saves it.

import { requireNumber, requirePositive, requireRate } from "./numbers.js";
import { Optimizer } from "./optimizer.js";

/**
 * Adagrad (Duchi, Hazan & Singer 2011): a <- a + g², and w <- w - learningRate * g / √(a +
 * epsilon), the sum a starting at initialAccumulatorValue. Each weight's steps shrink as its
 * gradients add up, the more the larger they were. With learningRateDecay, update t steps by
 * learningRate / (1 + (t - 1) * learningRateDecay). torch.optim.Adagrad's (form "pytorch") adds
 * epsilon outside the square root, √a + epsilon, and starts its sum at 0.
 */
export class Adagrad extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "adagrad";
    static className = "Adagrad";
    static options = ["initialAccumulatorValue", "epsilon", "learningRateDecay"];
    static pytorchDefaults = { "learningRate": 0.01, "initialAccumulatorValue": 0, "epsilon": 1e-10 };

    /**
     * @param options the optimizer options (learningRate 0.01 in form "pytorch"), and
     * - initialAccumulatorValue: where the sum of squared gradients starts. Default 0.1 (form
     *                   "pytorch": 0).
     * - epsilon:        keeps the division stable. Default 1e-7 (form "pytorch": 1e-10).
     * - learningRateDecay: how fast the steps shrink with the count of updates (torch.optim's
     *                   lr_decay), a non-negative number. Default 0.
     */
    constructor(options = {}) {
        super(options);
        const { initialAccumulatorValue = this.defaultOf("initialAccumulatorValue", 0.1), epsilon = this.defaultOf("epsilon", 1e-7), learningRateDecay = 0 } = options;
        this.initialAccumulatorValue = requireNumber("initialAccumulatorValue", initialAccumulatorValue, (start) => start >= 0, "a non-negative number");
        this.epsilon = requirePositive("epsilon", epsilon);
        this.learningRateDecay = requireRate("learningRateDecay", learningRateDecay);
    }

    settings() {
        const { initialAccumulatorValue, epsilon, learningRateDecay } = this;
        return { ...super.settings(), initialAccumulatorValue, epsilon, ...(learningRateDecay === 0 ? {} : { learningRateDecay }) };
    }

    apply(graph, ops, updates, learningRate) {
        const { initialAccumulatorValue, epsilon, learningRateDecay } = this;
        const pytorch = this.form === "pytorch";
        // The step's learning rate, decayed by the count of updates: one float64 scalar.
        const rate = learningRateDecay === 0 ? learningRate : ops.div(learningRate, ops.add(ops.mul(ops.sub(this.updateCount(graph, ops), 1), learningRateDecay), 1));
        this.updateEach(graph, ops, updates, learningRate, ({ gradient, slot, scalar }) => {
            const a = slot("a", initialAccumulatorValue);
            const sum = ops.add(ops.read(a), ops.mul(gradient, gradient));
            ops.assign(a, sum);
            const step = pytorch ?
                ops.mul(ops.div(gradient, ops.add(ops.sqrt(sum), epsilon)), scalar(rate)) :
                ops.div(ops.mul(gradient, scalar(rate)), ops.sqrt(ops.add(sum, epsilon)));
            return (weight) => ops.sub(weight, step);
        });
    }
}
