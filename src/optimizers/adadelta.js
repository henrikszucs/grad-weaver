// Adadelta, as Keras's: steps scaled by the ratio of two running averages, of the squared
// updates and of the squared gradients. Both averages are variables of the graph, so that a
// checkpoint saves them.

import { requireDecay, requirePositive } from "./numbers.js";
import { Optimizer, runningAverageOfSquares } from "./optimizer.js";

/**
 * Adadelta (Zeiler 2012): a <- rho * a + (1 - rho) * g²; the change Δ = -√(d + epsilon) * g /
 * √(a + epsilon); d <- rho * d + (1 - rho) * Δ²; w <- w + learningRate * Δ. The paper has no
 * learning rate (1, as PyTorch's default); Keras's default, 0.001, is kept here.
 */
export class Adadelta extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "adadelta";
    static className = "Adadelta";
    static options = ["rho", "epsilon"];

    /**
     * @param options the optimizer options, and
     * - rho:     decay of both averages. Default 0.95.
     * - epsilon: keeps the division stable, and starts the steps. Default 1e-7.
     */
    constructor(options = {}) {
        super(options);
        const { rho = 0.95, epsilon = 1e-7 } = options;
        this.rho = requireDecay("rho", rho);
        this.epsilon = requirePositive("epsilon", epsilon);
    }

    settings() {
        return { ...super.settings(), "rho": this.rho, "epsilon": this.epsilon };
    }

    apply(graph, ops, updates, learningRate) {
        const { rho, epsilon } = this;
        this.updateEach(graph, ops, updates, learningRate, ({ gradient, slot, scalar }) => {
            const a = slot("a");
            const d = slot("d");
            const squares = runningAverageOfSquares(ops, ops.read(a), gradient, rho);
            ops.assign(a, squares);
            const previous = ops.read(d);
            const delta = ops.neg(ops.div(ops.mul(ops.sqrt(ops.add(previous, epsilon)), gradient), ops.sqrt(ops.add(squares, epsilon))));
            ops.assign(d, runningAverageOfSquares(ops, previous, delta, rho));
            const change = ops.mul(delta, scalar(learningRate));
            return (weight) => ops.add(weight, change);
        });
    }
}
