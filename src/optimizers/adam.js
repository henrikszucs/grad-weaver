// Adam, the built-in optimizer, and AMSGrad as its option. Its state (the count of updates and
// two running averages per variable, and with AMSGrad the largest of the second) is kept in
// variables of the graph, so that a checkpoint saves it.

import { requireBoolean, requireDecay, requirePositive } from "./numbers.js";
import { oneMinusPower, Optimizer, runningAverage, runningAverageOfSquares } from "./optimizer.js";

/**
 * Adam (Kingma & Ba 2015): each variable gets its own step size, from running averages of its
 * gradient (m) and of its squared gradient (v). With amsgrad (Reddi et al. 2018), the largest v
 * so far takes v's place, so that a step never grows because the gradients became smaller.
 * torch.optim.Adam's rule (form "pytorch") is the same, with its weight decay added to the
 * gradient and an epsilon of 1e-8.
 */
export class Adam extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "adam";
    static className = "Adam";
    static options = ["beta1", "beta2", "epsilon", "amsgrad"];
    static pytorchDefaults = { "epsilon": 1e-8 };

    /**
     * @param options the optimizer options, and
     * - beta1:   decay of the gradient average. Default 0.9.
     * - beta2:   decay of the squared-gradient average. Default 0.999.
     * - epsilon: keeps the division stable. Default 1e-7 (form "pytorch": 1e-8).
     * - amsgrad: divide by the largest squared-gradient average so far. Default false.
     */
    constructor(options = {}) {
        super(options);
        const { beta1 = 0.9, beta2 = 0.999, epsilon = this.defaultOf("epsilon", 1e-7), amsgrad = false } = options;
        this.beta1 = requireDecay("beta1", beta1);
        this.beta2 = requireDecay("beta2", beta2);
        this.epsilon = requirePositive("epsilon", epsilon);
        this.amsgrad = requireBoolean("amsgrad", amsgrad);
    }

    settings() {
        return { ...super.settings(), "beta1": this.beta1, "beta2": this.beta2, "epsilon": this.epsilon, ...(this.amsgrad ? { "amsgrad": true } : {}) };
    }

    apply(graph, ops, updates, learningRate) {
        const { beta1, beta2, epsilon, amsgrad } = this;

        // The averages start at zero, which biases them towards zero in the first steps.
        // Dividing by 1 - beta^t corrects that.
        const t = this.updateCount(graph, ops);
        const correction1 = oneMinusPower(ops, beta1, t);
        const correction2 = oneMinusPower(ops, beta2, t);

        this.updateEach(graph, ops, updates, learningRate, ({ gradient, slot, scalar }) => {
            const m = slot("m");
            const v = slot("v");
            const average = runningAverage(ops, ops.read(m), gradient, beta1);
            const averageOfSquares = runningAverageOfSquares(ops, ops.read(v), gradient, beta2);
            ops.assign(m, average);
            ops.assign(v, averageOfSquares);
            let squares = averageOfSquares;
            if (amsgrad) {
                const largest = slot("vhat");
                squares = ops.maximum(ops.read(largest), averageOfSquares);
                ops.assign(largest, squares);
            }
            const change = ops.div(
                ops.mul(ops.div(average, scalar(correction1)), scalar(learningRate)),
                ops.add(ops.sqrt(ops.div(squares, scalar(correction2))), epsilon)
            );
            return (weight) => ops.sub(weight, change);
        });
    }
}
