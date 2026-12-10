// Bidirectional: a recurrent layer that reads a sequence forwards and a copy of it that reads it
// backwards, with weights of their own, their outputs joined. Both are built inside it
// (buildInner() in layer.js), as Keras names them: "<bidirectional>/forward_<layer>/kernel" and
// "<bidirectional>/backward_<layer>/kernel".

import { buildInner, Layer, layerState } from "../layer.js";
import { Recurrent } from "./recurrent.js";

const MERGE_MODES = ["concat", "sum", "mul", "ave", null];

// Checks that `layer` is a recurrent layer of its own, for the Bidirectional `owner`.
function requireOwnRecurrent(owner, layer, option) {
    if (!(layer instanceof Recurrent)) {
        throw new TypeError(`Layer "${owner.name}": "${option}" must be a recurrent layer, such as new gw.layers.LSTM({ units: 32 }).`);
    }
    const state = layerState(layer);
    if (state.original !== layer || state.sources.length > 0 || state.input) {
        throw new TypeError(`Layer "${owner.name}": its "${option}" must be a layer of its own: not connected, not a model input, and not made by share().`);
    }
    return layer;
}

/**
 * Runs a recurrent layer forwards and a copy of it backwards over the same sequence, and joins
 * their outputs, so that each step's output knows the steps before it and after it. With
 * `returnSequences` the backward layer's outputs are put back in the order of the steps, and a
 * masked step's outputs are zeros; with `returnState`, the forward layer's states follow the
 * output, then the backward layer's.
 */
export class Bidirectional extends Layer {
    static typeName = "bidirectional";
    static className = "Bidirectional";
    static options = ["layer", "backwardLayer", "mergeMode"];

    /**
     * @param options the layer options, and
     * - layer:         the recurrent layer that reads forwards
     * - backwardLayer: the one that reads backwards (goBackwards: true), with the same
     *                  returnSequences, returnState and mask, and with a mergeMode of "sum",
     *                  "mul" or "ave" the same units. Default: a copy of `layer` that reads
     *                  backwards.
     * - mergeMode:     how the two outputs are joined: "concat" (on the last axis), "sum", "mul",
     *                  "ave", or null for both as outputs of their own. Default "concat".
     */
    constructor(options = {}) {
        super(options);
        const { layer, backwardLayer, mergeMode = "concat" } = options;
        const forward = requireOwnRecurrent(this, layer, "layer");
        if (forward.goBackwards) {
            throw new TypeError(`Layer "${this.name}": its "layer" reads forwards, so it must not have goBackwards.`);
        }
        const backward = backwardLayer === undefined ? forward.reversed() : requireOwnRecurrent(this, backwardLayer, "backwardLayer");
        if (backward === forward) {
            throw new TypeError(`Layer "${this.name}": "layer" and "backwardLayer" must be two layers.`);
        }
        if (!backward.goBackwards) {
            throw new TypeError(`Layer "${this.name}": its "backwardLayer" must read backwards, with goBackwards: true.`);
        }
        for (const option of ["returnSequences", "returnState", "mask"]) {
            if (backward[option] !== forward[option]) {
                throw new TypeError(`Layer "${this.name}": its two layers need the same "${option}".`);
            }
        }
        if (!MERGE_MODES.includes(mergeMode)) {
            throw new TypeError(`Layer "${this.name}": "mergeMode" must be "concat", "sum", "mul", "ave" or null.`);
        }
        // Outputs joined element by element need one size: other sizes would not add, or an
        // output of one unit would broadcast over the other's.
        if (["sum", "mul", "ave"].includes(mergeMode) && backward.units !== forward.units) {
            throw new TypeError(`Layer "${this.name}": with "mergeMode" "${mergeMode}" its two layers need the same "units", but they have ${forward.units} and ${backward.units}.`);
        }
        this.forwardLayer = forward;
        this.backwardLayer = backward;
        this.mergeMode = mergeMode;
        // The paths of their variables, as Keras names them: a backward layer that is a copy
        // takes the forward layer's name.
        this.paths = { "forward": `forward_${forward.name}`, "backward": `backward_${backwardLayer === undefined ? forward.name : backward.name}` };
    }

    build(shapes) {
        buildInner(this, this.forwardLayer, shapes, { "path": this.paths.forward, "stream": "forward" });
        buildInner(this, this.backwardLayer, shapes, { "path": this.paths.backward, "stream": "backward" });
    }

    call(inputs, ops) {
        const { forwardLayer, backwardLayer } = this;
        const sequences = forwardLayer.returnSequences;
        const forward = forwardLayer.unroll(inputs, ops, { "zeroMasked": sequences });
        const backward = backwardLayer.unroll(inputs, ops, { "zeroMasked": sequences });
        // The backward layer read the steps from the last: its outputs go back in their order.
        const ahead = sequences ? forwardLayer.sequenceOf(ops, forward.outputs) : forward.outputs.at(-1);
        const behind = sequences ? backwardLayer.sequenceOf(ops, [...backward.outputs].reverse()) : backward.outputs.at(-1);
        const states = forwardLayer.returnState ? [...forward.states, ...backward.states] : [];
        return [...this.merged(ops, ahead, behind), ...states];
    }

    // The two outputs joined, as a list of outputs.
    merged(ops, ahead, behind) {
        switch (this.mergeMode) {
            case "concat":
                return [ops.concat([ahead, behind], -1)];
            case "sum":
                return [ops.add(ahead, behind)];
            case "mul":
                return [ops.mul(ahead, behind)];
            case "ave":
                return [ops.mul(ops.add(ahead, behind), 0.5)];
            default:
                return [ahead, behind];
        }
    }
}
