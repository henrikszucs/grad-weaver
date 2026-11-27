// Public gw.losses. A loss is written in ops, like a layer, so it runs on every backend.

import { nextName, typeNameOf } from "../core/naming.js";

export class Loss {
    constructor(options = {}) {
        if (options === null || typeof options !== "object") {
            throw new TypeError("Loss options must be an object.");
        }
        this.name = options.name ?? nextName(typeNameOf(this));
    }

    // Custom losses: return one value per sample (shape [batch]).
    // `yTrue` and `yPred` have the shape of the model output, with the batch dimension.
    call(yTrue, yPred, ops) {
        throw new Error(`Loss "${this.name}" does not implement call(yTrue, yPred, ops).`);
    }
}

// The mean of the squared differences over all values of a sample.
export class MeanSquaredError extends Loss {
    static typeName = "meanSquaredError";

    call(yTrue, yPred, ops) {
        const difference = ops.sub(yPred, yTrue);
        const squared = ops.mul(difference, difference);
        // Every axis but the batch.
        const axes = squared.shape.slice(1).map((_, index) => index + 1);
        return axes.length > 0 ? ops.reduceMean(squared, axes) : squared;
    }
}
