// AdamW: Adam with decoupled weight decay. The decay comes in through Adam's decayed(); the
// update and the state are Adam's, so a checkpoint holds the same variables as Adam's.

import { Adam } from "./adam.js";

/**
 * AdamW (Loshchilov & Hutter 2019), as in Keras: Adam, where in every step each trained
 * variable first decays, w <- w - learningRate * weightDecay * w, and then gets Adam's update.
 * The decay is decoupled from the gradient: it does not pass through Adam's averages, so it
 * shrinks every weight by the same share of its value, however large its gradients are.
 */
export class AdamW extends Adam {
    // The name a saved model gives it (class names do not survive the build).
    static typeName = "adamw";
    static className = "AdamW";
    static options = ["weightDecay"];

    /**
     * @param options Adam's options, and
     * - weightDecay: the share of its value that a weight loses in a step, per unit of the
     *                learning rate. 0 gives Adam's results. Default 0.004.
     */
    constructor(options = {}) {
        super(options);
        const { weightDecay = 0.004 } = options;
        if (typeof weightDecay !== "number" || !(Number.isFinite(weightDecay) && weightDecay >= 0)) {
            throw new TypeError("\"weightDecay\" must be a non-negative finite number.");
        }
        this.weightDecay = weightDecay;
    }

    settings() {
        return { ...super.settings(), "weightDecay": this.weightDecay };
    }

    // w - learningRate * weightDecay * w, in the dtype of the update (float32 at least). The
    // factor is one scalar, calculated in float64 as Adam's bias corrections are, and rounded
    // once. Without a decay nothing is emitted, so that the graph is Adam's.
    decayed(ops, weight, learningRate) {
        if (this.weightDecay === 0) {
            return weight;
        }
        const share = ops.mul(learningRate, this.weightDecay);
        const factor = share.dtype === weight.dtype ? share : ops.cast(share, weight.dtype);
        return ops.sub(weight, ops.mul(weight, factor));
    }
}
