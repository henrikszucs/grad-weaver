// Nadam, as Keras's or as torch.optim.NAdam's (form "pytorch", whose momentum warms up slower):
// Adam with Nesterov momentum, whose momentum warms up over the first steps.
// Its state (the count of updates, the product of the momenta so far, and two running averages
// per variable) is kept in variables of the graph, so that a checkpoint saves it.

import { Constant } from "../initializers/index.js";
import { requireDecay, requirePositive } from "./numbers.js";
import { oneMinusPower, Optimizer, runningAverage, runningAverageOfSquares } from "./optimizer.js";

// How fast the momentum warms up: μt = beta1 * (1 - 0.5 * 0.96^(t * momentumDecay)), with a
// momentumDecay of 1 as Keras's (Dozat 2016 has 0.96^(t / 250), which torch.optim.NAdam's
// momentum_decay of 0.004 gives).
const WARMUP = 0.96;

/**
 * Nadam (Dozat 2016): the momentum of step t, μt = beta1 * (1 - 0.5 * 0.96^(t * momentumDecay)),
 * and the product of the momenta so far, P <- P * μt; m and v as Adam's; m̂ = μ(t+1) * m / (1 - P *
 * μ(t+1)) + (1 - μt) * g / (1 - P); v̂ = v / (1 - beta2^t); w <- w - learningRate * m̂ / (√v̂ +
 * epsilon). torch.optim.NAdam's (form "pytorch") is the same rule, its momentumDecay 0.004.
 */
export class Nadam extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "nadam";
    static className = "Nadam";
    static options = ["beta1", "beta2", "epsilon", "momentumDecay"];
    static pytorchDefaults = { "learningRate": 0.002, "epsilon": 1e-8, "momentumDecay": 0.004 };

    /**
     * @param options the optimizer options (learningRate 0.002 in form "pytorch"), and
     * - beta1:   decay of the gradient average, the momentum it warms up to. Default 0.9.
     * - beta2:   decay of the squared-gradient average. Default 0.999.
     * - epsilon: keeps the division stable. Default 1e-7 (form "pytorch": 1e-8).
     * - momentumDecay: how fast the momentum warms up, a positive number. Default 1 (form
     *            "pytorch": 0.004).
     */
    constructor(options = {}) {
        super(options);
        const { beta1 = 0.9, beta2 = 0.999, epsilon = this.defaultOf("epsilon", 1e-7), momentumDecay = this.defaultOf("momentumDecay", 1) } = options;
        this.beta1 = requireDecay("beta1", beta1);
        this.beta2 = requireDecay("beta2", beta2);
        this.epsilon = requirePositive("epsilon", epsilon);
        this.momentumDecay = requirePositive("momentumDecay", momentumDecay);
    }

    settings() {
        const { beta1, beta2, epsilon, momentumDecay } = this;
        return { ...super.settings(), beta1, beta2, epsilon, ...(momentumDecay === 1 ? {} : { momentumDecay }) };
    }

    apply(graph, ops, updates, learningRate) {
        const { beta1, beta2, epsilon, momentumDecay } = this;
        // The step's coefficients, float64 scalars: the momenta of this step and the next, the
        // product of the momenta (a variable of one element, which a GPU leaves to the host, as
        // the other float64 scalars), the coefficients of m and g in m̂, and v's correction.
        const t = this.updateCount(graph, ops);
        const momentumAt = (step) => ops.mul(ops.sub(1, ops.mul(ops.exp(ops.mul(step, momentumDecay * Math.log(WARMUP))), 0.5)), beta1);
        const momentum = momentumAt(t);
        const next = momentumAt(ops.add(t, 1));
        const variable = graph.addVariable("optimizer/momentumProduct", [], { "dtype": "float64", "trainable": false, "initializer": new Constant({ "value": 1 }) });
        const product = ops.mul(ops.read(variable), momentum);
        ops.assign(variable, product);
        const ofAverage = ops.div(next, ops.sub(1, ops.mul(product, next)));
        const ofGradient = ops.div(ops.sub(1, momentum), ops.sub(1, product));
        const correction = oneMinusPower(ops, beta2, t);

        this.updateEach(graph, ops, updates, learningRate, ({ gradient, slot, scalar }) => {
            const m = slot("m");
            const v = slot("v");
            const average = runningAverage(ops, ops.read(m), gradient, beta1);
            const averageOfSquares = runningAverageOfSquares(ops, ops.read(v), gradient, beta2);
            ops.assign(m, average);
            ops.assign(v, averageOfSquares);
            const estimate = ops.add(ops.mul(average, scalar(ofAverage)), ops.mul(gradient, scalar(ofGradient)));
            const change = ops.div(
                ops.mul(estimate, scalar(learningRate)),
                ops.add(ops.sqrt(ops.div(averageOfSquares, scalar(correction))), epsilon)
            );
            return (weight) => ops.sub(weight, change);
        });
    }
}
