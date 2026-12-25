// BatchNormalization: normalizes each feature with the statistics of the batch while the model
// trains, and with running averages of them otherwise: of the batch's variance, as Keras's, or of
// its unbiased estimate, as PyTorch's (movingVariance). It normalizes with the normalize op, which
// takes a native float, so other inputs are cast to float32 first.

import { inDType } from "../../activations/shared.js";
import { Ones, Zeros } from "../../initializers/index.js";
import { reducedCount } from "../../ops/definitions/rules.js";
import { Layer } from "../layer.js";
import { requireBoolean, requireInteger, requirePositive, requireStepsApart } from "../options.js";
import { featureAxis, normalizable, parameterOf } from "./shared.js";

/**
 * Normalizes each feature (an axis, by default the last: the channels of an image) to mean 0
 * and variance 1, then scales and shifts it by trained amounts, gamma and beta. While the model
 * trains, the mean and variance are those of the batch, over every other axis, and running
 * averages of them are kept. Otherwise those averages are used, so that a sample's result does
 * not depend on the rest of its batch. The average of the variance takes the batch's own, as
 * Keras's does, or with movingVariance "unbiased" its unbiased estimate, n / (n - 1) times it for
 * n values a feature, as PyTorch's running_var does.
 *
 * A frozen layer (`trainable: false`) uses its averages in the training pass too and never
 * updates them, as Keras does: a pretrained part of a model stays what it was.
 *
 * A layer on several paths (share()) normalizes each path with the statistics of its own batch
 * and updates its averages once per path, one after the other in the order the paths were
 * connected, as a PyTorch module called several times in a step does (the model chains the
 * paths' assignments: model/build/updates.js).
 */
// What turns a variance over `axes` of x into its unbiased estimate: n / (n - 1) for the n values
// it is of, a tensor where the batch dimension is among them. Of one value (which PyTorch refuses
// to train on) it is 1: that variance, 0, stays as it is.
function unbiasing(ops, x, axes, dtype) {
    const count = reducedCount(ops, x, axes, dtype);
    if (typeof count === "number") {
        return count / Math.max(count - 1, 1);
    }
    return ops.div(count, ops.maximum(ops.sub(count, 1), 1));
}

export class BatchNormalization extends Layer {
    static typeName = "batchNormalization";
    static className = "BatchNormalization";
    static options = ["axis", "momentum", "epsilon", "center", "scale", "movingVariance"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - axis:     the axis of the features, counting the batch dimension as axis 0. Default -1.
     * - momentum: how much of the running averages each step keeps. Default 0.99.
     * - epsilon:  added to the variance, so that a feature that does not vary is not divided
     *             by zero. Default 0.001.
     * - center:   true (the default) to shift by beta
     * - scale:    true (the default) to scale by gamma
     * - movingVariance: what the running average of the variance takes: "batch" (the default),
     *             the batch's variance, as Keras's; or "unbiased", its unbiased estimate, as
     *             PyTorch's. Both normalize with the batch's own variance while training.
     */
    constructor(options = {}) {
        super(options);
        const { axis = -1, momentum = 0.99, epsilon = 1e-3, center = true, scale = true, movingVariance = "batch" } = options;
        requireInteger(this, "axis", axis);
        if (typeof momentum !== "number" || !(momentum >= 0 && momentum <= 1)) {
            throw new TypeError(`Layer "${this.name}": "momentum" must be a number from 0 to 1.`);
        }
        this.axis = axis;
        this.momentum = momentum;
        this.epsilon = requirePositive(this, "epsilon", epsilon);
        this.center = requireBoolean(this, "center", center);
        this.scale = requireBoolean(this, "scale", scale);
        if (movingVariance !== "batch" && movingVariance !== "unbiased") {
            throw new TypeError(`Layer "${this.name}": "movingVariance" must be "batch" or "unbiased", but it is ${JSON.stringify(movingVariance)}.`);
        }
        // Not this.movingVariance, which is the average's variable.
        this.averagedVariance = movingVariance;
    }

    build([inputShape]) {
        const features = inputShape[featureAxis(this, this.axis, inputShape.length + 1) - 1];
        this.gamma = this.scale ? this.addVariable("gamma", [features], { "initializer": new Ones() }) : null;
        this.beta = this.center ? this.addVariable("beta", [features], { "initializer": new Zeros() }) : null;
        this.movingMean = this.addVariable("movingMean", [features], { "trainable": false });
        this.movingVariance = this.addVariable("movingVariance", [features], { "initializer": new Ones(), "trainable": false });
    }

    // Step by step where its axes leave the steps alone (see Layer.decode()).
    decode(inputs, ops, context) {
        requireStepsApart(this, this.axis, inputs[0].shape.length);
        return this.call(inputs, ops, context);
    }

    call([x], ops, context) {
        const input = normalizable(ops, x);
        const { dtype } = input;
        const rank = x.shape.length;
        const along = featureAxis(this, this.axis, rank);
        // A value per feature, shaped to broadcast along the feature axis.
        const perFeature = [x.shape[along], ...new Array(rank - 1 - along).fill(1)];
        const scale = parameterOf(ops, this.gamma, 1, dtype, perFeature);
        const offset = parameterOf(ops, this.beta, 0, dtype, perFeature);
        // A frozen layer keeps its averages: it normalizes with them in both passes.
        if (context.training && this.trainable) {
            const others = x.shape.map((_, axis) => axis).filter((axis) => axis !== along);
            const mean = ops.reduceMean(input, others);
            const variance = ops.variance(input, others);
            // The running averages of the statistics of the batch, updated when the step ends.
            for (const [variable, value] of [[this.movingMean, mean], [this.movingVariance, variance]]) {
                const kept = ops.mul(ops.read(variable), this.momentum);
                let taken = ops.cast(ops.stopGradient(value), variable.dtype);
                if (variable === this.movingVariance && this.averagedVariance === "unbiased") {
                    taken = ops.mul(taken, unbiasing(ops, input, others, taken.dtype));
                }
                const updated = ops.add(kept, ops.mul(taken, 1 - this.momentum));
                ops.assign(variable, inDType(ops, updated, variable.dtype));
            }
            // Normalized with those statistics (normalizeWith), an element-wise op that a GPU
            // computes with the work after it: normalize's kernel worked them out again.
            const spread = ops.add(variance, this.epsilon);
            return ops.normalizeWith(input, scale, offset, ops.reshape(mean, perFeature), ops.reshape(spread, perFeature), others);
        }
        const average = (variable) => ops.reshape(ops.cast(ops.read(variable), dtype), perFeature);
        const deviation = ops.sqrt(ops.add(average(this.movingVariance), this.epsilon));
        return ops.add(ops.mul(ops.div(ops.sub(input, average(this.movingMean)), deviation), scale), offset);
    }
}
