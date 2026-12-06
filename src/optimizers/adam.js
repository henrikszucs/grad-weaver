// Adam, the built-in optimizer. Its state (the count of updates and two running averages per
// variable) is kept in variables of the graph, so that a checkpoint saves it.

import { getDType } from "../core/dtype/index.js";
import { Optimizer, requireNumber } from "./optimizer.js";

/**
 * Adam (Kingma & Ba 2015): each variable gets its own step size, from running averages of its
 * gradient (m) and of its squared gradient (v).
 */
export class Adam extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "adam";
    static className = "Adam";
    static options = ["beta1", "beta2", "epsilon"];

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
            requireNumber(name, value, (beta) => beta >= 0 && beta < 1, "at least 0 and below 1");
        }
        requireNumber("epsilon", epsilon, (positive) => positive > 0, "a positive number");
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
            const weight = current.dtype === state ? current : ops.cast(current, state);
            const updated = ops.sub(this.decayed(ops, weight, learningRate), change);
            ops.assign(variable, updated.dtype === current.dtype ? updated : ops.cast(updated, current.dtype));
        }
    }

    // The weight that the change is subtracted from. `weight` is in the dtype the update is
    // calculated in, and `learningRate` is the step's float64 scalar. Adam emits no op here;
    // AdamW decays the weight.
    decayed(ops, weight, learningRate) {
        return weight;
    }
}
