// PaddingMask: which positions of a sequence hold real values and which hold padding, as the
// mask that MultiHeadAttention takes with `mask: true`.

import { Layer } from "./layer.js";

/**
 * Bools, true where x differs from `value`: x > value or value > x, compared exactly, without
 * arithmetic, for every dtype (the larger of two bools is their "or"). A NaN is neither larger
 * nor smaller than anything, so it counts as equal.
 */
export function differsFrom(ops, x, value) {
    return ops.maximum(ops.greater(x, value), ops.greater(value, x));
}

/**
 * Which positions of a sequence hold real values: an input [batch, ...] of any dtype (usually
 * token numbers, int32) gives bools of the same shape, true where the value differs from
 * `padding` and false where it equals it. Connect it to the tokens and give it to a
 * MultiHeadAttention with `mask: true`, as its last input, so that no step looks at padding.
 */
export class PaddingMask extends Layer {
    static typeName = "paddingMask";
    static stepwise = true;
    static className = "PaddingMask";
    static options = ["padding"];
    static inputCount = 1;

    /**
     * @param options the layer options, and
     * - padding: the value that marks padding, a finite number. Default 0.
     */
    constructor(options = {}) {
        super(options);
        const { padding = 0 } = options;
        if (typeof padding !== "number" || !Number.isFinite(padding)) {
            throw new TypeError(`Layer "${this.name}": "padding" must be a finite number.`);
        }
        this.padding = padding;
    }

    call([x], ops) {
        return differsFrom(ops, x, this.padding);
    }
}
