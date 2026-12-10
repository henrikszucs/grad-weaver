// LayerNormalization: normalizes each sample over its features, an axis or several. It normalizes
// with the normalize op, which takes a native float, so other inputs are cast to float32 first.

import { Ones, Zeros } from "../../initializers/index.js";
import { Layer } from "../layer.js";
import { requireBoolean, requirePositive, requireStepsApart } from "../options.js";
import { axesOf, keptShape, normalizable, parameterOf, requireAxis } from "./shared.js";

/**
 * Normalizes each sample over its features (an axis or several, by default the last) to mean 0
 * and variance 1, then scales and shifts each feature by trained amounts, gamma and beta. It
 * does not depend on the rest of the batch, so it trains and predicts alike.
 */
export class LayerNormalization extends Layer {
    static typeName = "layerNormalization";
    static className = "LayerNormalization";
    static options = ["axis", "epsilon", "center", "scale"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - axis:    the axis or axes to normalize over, counting the batch dimension as axis 0.
     *            Default -1. Gamma and beta have one value per element of those axes.
     * - epsilon: added to the variance. Default 0.001.
     * - center:  true (the default) to shift by beta
     * - scale:   true (the default) to scale by gamma
     */
    constructor(options = {}) {
        super(options);
        const { axis = -1, epsilon = 1e-3, center = true, scale = true } = options;
        this.axis = requireAxis(this, axis);
        this.epsilon = requirePositive(this, "epsilon", epsilon);
        this.center = requireBoolean(this, "center", center);
        this.scale = requireBoolean(this, "scale", scale);
    }

    build([inputShape]) {
        const shape = axesOf(this, this.axis, inputShape.length + 1).map((axis) => inputShape[axis - 1]);
        this.gamma = this.scale ? this.addVariable("gamma", shape, { "initializer": new Ones() }) : null;
        this.beta = this.center ? this.addVariable("beta", shape, { "initializer": new Zeros() }) : null;
    }

    // Step by step where its axes leave the steps alone (see Layer.decode()).
    decode(inputs, ops, context) {
        requireStepsApart(this, this.axis, inputs[0].shape.length);
        return this.call(inputs, ops, context);
    }

    call([x], ops) {
        const input = normalizable(ops, x);
        const axes = axesOf(this, this.axis, x.shape.length);
        // Gamma and beta, shaped to broadcast over the other axes.
        const kept = keptShape(x, axes);
        const scale = parameterOf(ops, this.gamma, 1, input.dtype, kept);
        const offset = parameterOf(ops, this.beta, 0, input.dtype, kept);
        return ops.normalize(input, scale, offset, axes, this.epsilon);
    }
}
