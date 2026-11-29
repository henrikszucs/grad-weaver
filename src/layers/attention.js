// MultiHeadAttention: each position of a sequence looks at the positions of another sequence (or
// of its own), with several heads, as in the Transformer (Vaswani et al. 2017).

import { getDType } from "../core/dtype/index.js";
import { isBatch } from "../core/graph/batch.js";
import { formatShape } from "../core/graph/shape.js";
import { requireSeed } from "../core/random.js";
import { GlorotUniform, Zeros } from "../initializers/index.js";
import { dropValues } from "./dropout.js";
import { Layer, requireInitializer } from "./layer.js";
import { differsFrom } from "./mask.js";

// What a masked score becomes: so far below any real score that softmax gives it a weight of 0.
// Finite, because a GPU may assume that its arithmetic sees no infinities. A step whose every
// score is masked gets equal scores, so equal weights: finite, where -Infinity would give NaN.
const MASKED = -1e9;

function positiveInteger(layer, option, value) {
    if (!Number.isInteger(value) || value < 1) {
        throw new TypeError(`Layer "${layer.name}": "${option}" must be a positive integer.`);
    }
    return value;
}

// Which pairs a causal mask keeps: position t of the query sees positions 0 to t, as Keras's
// use_causal_mask, also where the sequences differ in length.
function causalMask(steps, positions) {
    return Array.from({ "length": steps * positions }, (_, index) => (index % positions <= Math.floor(index / positions) ? 1 : 0));
}

// Checks the shape of a mask, without the batch dimension: one value per position of the key, or
// one per step of the query and position. build() checks the layer's mask, and call() checks it
// again for a node made by share(), whose sequences may differ in length.
function checkMask(layer, shape, steps, positions) {
    if (!(shape.length === 1 && shape[0] === positions) && !(shape.length === 2 && shape[0] === steps && shape[1] === positions)) {
        throw new RangeError(`Layer "${layer.name}": its mask must be [${positions}] (one value per position) or [${steps}, ${positions}] (per step and position) besides the batch dimension, but it is ${formatShape(shape)}.`);
    }
}

// Which pairs of step and position may be looked at, as bools that broadcast to the scores
// [batch, heads, steps, positions]: those that the mask input (bools, or numbers that are not 0)
// and the causal mask both allow, or null where neither is given.
function allowedPairs(ops, mask, causal, steps, positions) {
    let allowed = null;
    if (mask) {
        const bools = mask.dtype === "bool" ? mask : differsFrom(ops, mask, 0);
        // [batch, positions] -> [batch, 1, 1, positions]; [batch, steps, positions] -> [batch, 1, steps, positions]
        allowed = ops.reshape(bools, [mask.shape[0], 1, mask.shape.length === 3 ? steps : 1, positions]);
    }
    if (causal) {
        const pairs = ops.constant(causalMask(steps, positions), [steps, positions], "bool");
        // The smaller of two bools is their "and".
        allowed = allowed ? ops.minimum(allowed, pairs) : pairs;
    }
    return allowed;
}

/**
 * Multi-head attention, as Keras's MultiHeadAttention. Connected to a query sequence
 * [batch, steps, features], and optionally to a value sequence and a key sequence
 * [batch, positions, features] (default: the query, and the key defaults to the value). Each head
 * projects them to queries and keys of `keyDim` numbers and to values of `valueDim`, weighs the
 * values of all positions by softmax(query . key / sqrt(keyDim)), and the results of the heads,
 * joined, are projected to [batch, steps, outputDim]. With `causal`, step t sees positions 0 to t
 * only: a model that writes a sequence does not see what comes next. With `mask`, the last input
 * says which positions each step may see: [batch, positions] (a PaddingMask of the tokens) or
 * [batch, steps, positions], bools or numbers (0: may not). A step that may see no position at
 * all weighs every position alike (softmax of equal scores): its result is finite but means
 * nothing, and such steps are usually padding, whose results the loss ignores.
 */
export class MultiHeadAttention extends Layer {
    static typeName = "multiHeadAttention";

    /**
     * @param options the layer options, and
     * - heads:             the number of heads
     * - keyDim:            the size of each head's queries and keys
     * - valueDim:          the size of each head's values. Default: keyDim.
     * - outputDim:         the size of the result's last axis. Default: the query's.
     * - causal:            true: each step sees itself and the steps before it only. Default false.
     * - mask:              true: the last input, after the sequences, is a mask of what each step
     *                      may see. Default false.
     * - dropout:           the share of attention weights set to zero while training. Default 0.
     * - seed:              of that dropout. Default 0.
     * - useBias:           default true
     * - kernelInitializer: default GlorotUniform
     * - biasInitializer:   default Zeros
     */
    constructor(options = {}) {
        super(options);
        const { heads, keyDim, valueDim = keyDim, outputDim = null, causal = false, mask = false, dropout = 0, seed = 0, useBias = true,
            kernelInitializer = new GlorotUniform(), biasInitializer = new Zeros() } = options;
        this.heads = positiveInteger(this, "heads", heads);
        this.keyDim = positiveInteger(this, "keyDim", keyDim);
        this.valueDim = positiveInteger(this, "valueDim", valueDim);
        this.outputDim = outputDim === null ? null : positiveInteger(this, "outputDim", outputDim);
        if (typeof dropout !== "number" || !(dropout >= 0 && dropout < 1)) {
            throw new TypeError(`Layer "${this.name}": "dropout" must be a number from 0 up to, but not including, 1.`);
        }
        this.causal = Boolean(causal);
        this.mask = Boolean(mask);
        this.dropout = dropout;
        this.seed = requireSeed(seed, `Layer "${this.name}": "seed"`);
        this.useBias = Boolean(useBias);
        this.kernelInitializer = requireInitializer(this, "kernelInitializer", kernelInitializer, "GlorotUniform");
        this.biasInitializer = requireInitializer(this, "biasInitializer", biasInitializer, "Zeros");
    }

    build(shapes) {
        // With a mask, the last input is the mask; the others are the sequences.
        const sequences = this.mask ? shapes.slice(0, -1) : shapes;
        if (sequences.length < 1 || sequences.length > 3) {
            const connected = `${shapes.length} ${shapes.length === 1 ? "is" : "are"} connected`;
            throw new RangeError(this.mask
                ? `Layer "${this.name}" takes one to three inputs (query, value, key) and then its mask, but ${connected}.`
                : `Layer "${this.name}" takes one to three inputs (query, value, key), but ${connected}.`);
        }
        for (const shape of sequences) {
            if (shape.length !== 2) {
                throw new RangeError(`Layer "${this.name}" takes sequences [batch, steps, features], but got an input of ${formatShape(shape)} besides the batch dimension.`);
            }
        }
        const [query, value = query, key = value] = sequences;
        if (key[0] !== value[0]) {
            throw new RangeError(`Layer "${this.name}": the key and the value need one number of positions, but have ${key[0]} and ${value[0]}.`);
        }
        if (this.mask) {
            checkMask(this, shapes.at(-1), query[0], key[0]);
        }
        const projection = (name, inputs, units) => ({
            "kernel": this.addVariable(`${name}/kernel`, [inputs, units], { "initializer": this.kernelInitializer }),
            "bias": this.useBias ? this.addVariable(`${name}/bias`, [units], { "initializer": this.biasInitializer }) : null
        });
        this.projections = {
            "query": projection("query", query[1], this.heads * this.keyDim),
            "key": projection("key", key[1], this.heads * this.keyDim),
            "value": projection("value", value[1], this.heads * this.valueDim),
            "output": projection("output", this.heads * this.valueDim, this.outputDim ?? query[1])
        };
    }

    call(inputs, ops, context) {
        const sequences = this.mask ? inputs.slice(0, -1) : inputs;
        const mask = this.mask ? inputs.at(-1) : null;
        const [query, value = query, key = value] = sequences;
        for (const input of sequences) {
            if (!isBatch(input.shape[0]) || getDType(input.dtype).kind !== "float") {
                throw new TypeError(`Layer "${this.name}" takes float sequences with the batch dimension first, but got ${formatShape(input.shape)} of ${input.dtype}.`);
            }
        }
        const { heads, keyDim, valueDim, projections } = this;
        const steps = query.shape[1];
        const positions = key.shape[1];
        if (mask) {
            if (!isBatch(mask.shape[0])) {
                throw new TypeError(`Layer "${this.name}" takes a mask with the batch dimension first, but got ${formatShape(mask.shape)} of ${mask.dtype}.`);
            }
            checkMask(this, mask.shape.slice(1), steps, positions);
        }
        const project = (x, { kernel, bias }) => {
            const product = ops.matmul(x, ops.read(kernel));
            return bias ? ops.add(product, ops.read(bias)) : product;
        };
        // [batch, length, heads * size] -> [batch, length, heads, size], reordered by `axes`.
        const perHead = (x, length, size, axes) => ops.transpose(ops.reshape(x, [x.shape[0], length, heads, size]), axes);

        // The queries are scaled before the product, as in Keras.
        const queries = perHead(ops.mul(project(query, projections.query), 1 / Math.sqrt(keyDim)), steps, keyDim, [0, 2, 1, 3]);
        const keys = perHead(project(key, projections.key), positions, keyDim, [0, 2, 3, 1]);
        const values = perHead(project(value, projections.value), positions, valueDim, [0, 2, 1, 3]);

        // [batch, heads, steps, positions]: how well each query fits each key.
        let scores = ops.matmul(queries, keys);
        const allowed = allowedPairs(ops, mask, this.causal, steps, positions);
        if (allowed) {
            scores = ops.select(allowed, scores, MASKED);
        }
        let weights = ops.softmax(scores);
        if (context.training && this.dropout > 0) {
            weights = dropValues(ops, context, weights, this.dropout, this.seed);
        }
        // [batch, heads, steps, valueDim] -> [batch, steps, heads * valueDim]
        const mixed = ops.matmul(weights, values);
        const joined = ops.reshape(ops.transpose(mixed, [0, 2, 1, 3]), [mixed.shape[0], steps, heads * valueDim]);
        return project(joined, projections.output);
    }
}
