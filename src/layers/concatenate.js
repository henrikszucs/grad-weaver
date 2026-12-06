// Concatenate: joins its inputs along an axis, with the concat op.

import { promote } from "../core/dtype/index.js";
import { Layer } from "./layer.js";

/**
 * Joins its inputs along an axis (by default the last), counting the batch dimension as axis
 * 0, which cannot be joined. The inputs must agree on every other dimension. Inputs of
 * different dtypes are converted to one that holds them all.
 */
export class Concatenate extends Layer {
    static typeName = "concatenate";
    static className = "Concatenate";
    static options = ["axis"];

    /**
     * @param options the layer options, and
     * - axis: default -1
     */
    constructor(options = {}) {
        super(options);
        const { axis = -1 } = options;
        if (!Number.isInteger(axis)) {
            throw new TypeError(`Layer "${this.name}": "axis" must be an integer.`);
        }
        this.axis = axis;
    }

    call(inputs, ops) {
        if (inputs.length < 2) {
            throw new RangeError(`Layer "${this.name}" joins two or more inputs, but ${inputs.length} is connected to it.`);
        }
        const dtype = inputs.map((input) => input.dtype).reduce((a, b) => promote(a, b));
        return ops.concat(inputs.map((input) => (input.dtype === dtype ? input : ops.cast(input, dtype))), this.axis);
    }
}
