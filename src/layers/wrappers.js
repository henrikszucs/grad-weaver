// The layers that hold another layer inside them: TimeDistributed, which applies its layer to
// every step of a sequence. The inner layer is built inside the outer one (buildInner() in
// layer.js): its variables are named after the outer layer, and it belongs to the same model.

import { BATCH, isBatch } from "../core/graph/batch.js";
import { formatShape } from "../core/graph/shape.js";
import { buildInner, Layer, layerState } from "./layer.js";

/**
 * Applies a layer to every step of a sequence, with the same weights: [batch, steps, ...] gives
 * [batch, steps, ...] of the layer's result for each step, such as a Conv2D for every frame of a
 * video. The steps join the batch for the inner layer (a reshape), and leave it again after.
 * The inner layer must be a layer of its own, created for this one: not connected and not used
 * elsewhere. Freezing this layer (`trainable: false`) freezes the inner one too.
 */
export class TimeDistributed extends Layer {
    static typeName = "timeDistributed";
    static className = "TimeDistributed";
    static options = ["layer"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - layer: the layer to apply to every step
     */
    constructor(options = {}) {
        super(options);
        const { layer } = options;
        if (!(layer instanceof Layer)) {
            throw new TypeError(`Layer "${this.name}": "layer" must be a layer, such as new gw.layers.Dense({ units: 8 }).`);
        }
        const state = layerState(layer);
        if (state.original !== layer || state.sources.length > 0 || state.input) {
            throw new TypeError(`Layer "${this.name}": its "layer" must be a layer of its own: not connected, not a model input, and not made by share().`);
        }
        this.layer = layer;
    }

    // The input's steps, which join the batch for the inner layer.
    stepsOf(shape) {
        if (shape.length < 3 || !isBatch(shape[0])) {
            throw new RangeError(`Layer "${this.name}" takes sequences [batch, steps, ...] with at least one dimension after the steps, but got ${formatShape(shape)}.`);
        }
        return shape[1];
    }

    build([inputShape]) {
        this.stepsOf([BATCH, ...inputShape]);
        buildInner(this, this.layer, [inputShape.slice(1)]);
    }

    call([x], ops, context) {
        const steps = this.stepsOf(x.shape);
        // [batch, steps, ...] to [batch * steps, ...]: the -1 takes in the batch.
        const merged = ops.reshape(x, [-1, ...x.shape.slice(2)]);
        const produced = this.layer.call([merged], ops, context);
        if (Array.isArray(produced) && produced.length !== 1) {
            throw new RangeError(`Layer "${this.name}" applies a layer of one result, but "${this.layer.name}" gives ${produced.length}.`);
        }
        const result = Array.isArray(produced) ? produced[0] : produced;
        return ops.reshape(result, [-1, steps, ...result.shape.slice(1)]);
    }
}
