// SGD: gradient descent, with momentum and Nesterov's momentum as options, as Keras's, or as
// torch.optim.SGD's (form "pytorch"), with its dampening. The velocity or buffer is kept in a
// variable of the graph, so that a checkpoint saves it.

import { requireBoolean, requireShare } from "./numbers.js";
import { Optimizer } from "./optimizer.js";

/**
 * Stochastic gradient descent: w <- w - learningRate * g. With momentum (Keras's form), a
 * velocity m <- momentum * m - learningRate * g, and w <- w + m; with Nesterov's, w <- w +
 * momentum * m - learningRate * g, from the new m. torch.optim.SGD's (form "pytorch") keeps a
 * buffer without the learning rate, b <- momentum * b + (1 - dampening) * g (b = g on the first
 * step), and w <- w - learningRate * b, or with Nesterov's w <- w - learningRate * (g + momentum
 * * b): the two forms step alike only while the learning rate stays the same.
 */
export class SGD extends Optimizer {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "sgd";
    static className = "SGD";
    static options = ["momentum", "nesterov", "dampening"];
    static defaultLearningRate = 0.01;
    static pytorchDefaults = { "learningRate": 0.001 };

    /**
     * @param options the optimizer options (learningRate 0.01 by default, 0.001 in form
     *                "pytorch"), and
     * - momentum:  how much of the velocity stays from step to step, from 0 (none: no velocity is
     *              kept) to 1. Default 0.
     * - nesterov:  Nesterov's momentum, which steps from where the velocity leads. Default false.
     * - dampening: form "pytorch" alone: the share of each gradient that does not go into the
     *              buffer, from 0 to 1. Default 0.
     */
    constructor(options = {}) {
        super(options);
        const { momentum = 0, nesterov = false } = options;
        this.momentum = requireShare("momentum", momentum);
        this.nesterov = requireBoolean("nesterov", nesterov);
        this.dampening = requireShare("dampening", this.pytorchOption(options, "dampening") ?? 0);
        if (this.form === "pytorch" && nesterov && (momentum === 0 || this.dampening !== 0)) {
            throw new TypeError("In form \"pytorch\", Nesterov's momentum needs a momentum above 0 and no dampening, as torch.optim.SGD's.");
        }
    }

    settings() {
        return { ...super.settings(), "momentum": this.momentum, "nesterov": this.nesterov, ...(this.dampening === 0 ? {} : { "dampening": this.dampening }) };
    }

    apply(graph, ops, updates, learningRate) {
        if (this.form === "pytorch") {
            this.applyPytorch(graph, ops, updates, learningRate);
            return;
        }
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

    // torch.optim.SGD's rule. Its buffer starts as the first gradient, which a buffer of zeros
    // gives as well, but with dampening: there the first update (from the count of updates)
    // takes the gradient whole.
    applyPytorch(graph, ops, updates, learningRate) {
        const { momentum, nesterov, dampening } = this;
        const first = momentum !== 0 && dampening !== 0 ? ops.equal(this.updateCount(graph, ops), 1) : null;
        this.updateEach(graph, ops, updates, learningRate, ({ gradient, slot, scalar }) => {
            let direction = gradient;
            if (momentum !== 0) {
                const b = slot("b");
                const kept = ops.mul(ops.read(b), momentum);
                const buffer = first === null ? ops.add(kept, gradient) : ops.select(first, gradient, ops.add(kept, ops.mul(gradient, 1 - dampening)));
                ops.assign(b, buffer);
                direction = nesterov ? ops.add(gradient, ops.mul(buffer, momentum)) : buffer;
            }
            const change = ops.mul(direction, scalar(learningRate));
            return (weight) => ops.sub(weight, change);
        });
    }
}
