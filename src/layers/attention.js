// MultiHeadAttention: each position of a sequence looks at the positions of another sequence (or
// of its own), with several heads, as in the Transformer (Vaswani et al. 2017).

import { getDType } from "../core/dtype/index.js";
import { isBatch } from "../core/graph/batch.js";
import { formatShape } from "../core/graph/shape.js";
import { requireSeed } from "../core/random.js";
import { GlorotUniform, Zeros } from "../initializers/index.js";
import { dropValues } from "./dropout.js";
import { Layer, requireInitializer } from "./layer.js";

// What a masked score becomes: so far below any real score that softmax gives it a weight of 0.
// Finite, because a GPU may assume that its arithmetic sees no infinities.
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

/**
 * Multi-head attention, as Keras's MultiHeadAttention. Connected to a query sequence
 * [batch, steps, features], and optionally to a value sequence and a key sequence
 * [batch, positions, features] (default: the query, and the key defaults to the value). Each head
 * projects them to queries and keys of `keyDim` numbers and to values of `valueDim`, weighs the
 * values of all positions by softmax(query . key / sqrt(keyDim)), and the results of the heads,
 * joined, are projected to [batch, steps, outputDim]. With `causal`, step t sees positions 0 to t
 * only: a model that writes a sequence does not see what comes next.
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
     * - dropout:           the share of attention weights set to zero while training. Default 0.
     * - seed:              of that dropout. Default 0.
     * - useBias:           default true
     * - kernelInitializer: default GlorotUniform
     * - biasInitializer:   default Zeros
     */
    constructor(options = {}) {
        super(options);
        const { heads, keyDim, valueDim = keyDim, outputDim = null, causal = false, dropout = 0, seed = 0, useBias = true,
            kernelInitializer = new GlorotUniform(), biasInitializer = new Zeros() } = options;
        this.heads = positiveInteger(this, "heads", heads);
        this.keyDim = positiveInteger(this, "keyDim", keyDim);
        this.valueDim = positiveInteger(this, "valueDim", valueDim);
        this.outputDim = outputDim === null ? null : positiveInteger(this, "outputDim", outputDim);
        if (typeof dropout !== "number" || !(dropout >= 0 && dropout < 1)) {
            throw new TypeError(`Layer "${this.name}": "dropout" must be a number from 0 up to, but not including, 1.`);
        }
        this.causal = Boolean(causal);
        this.dropout = dropout;
        this.seed = requireSeed(seed, `Layer "${this.name}": "seed"`);
        this.useBias = Boolean(useBias);
        this.kernelInitializer = requireInitializer(this, "kernelInitializer", kernelInitializer, "GlorotUniform");
        this.biasInitializer = requireInitializer(this, "biasInitializer", biasInitializer, "Zeros");
    }

    build(shapes) {
        if (shapes.length < 1 || shapes.length > 3) {
            throw new RangeError(`Layer "${this.name}" takes one to three inputs (query, value, key), but ${shapes.length} are connected.`);
        }
        for (const shape of shapes) {
            if (shape.length !== 2) {
                throw new RangeError(`Layer "${this.name}" takes sequences [batch, steps, features], but got an input of ${formatShape(shape)} besides the batch dimension.`);
            }
        }
        const [query, value = query, key = value] = shapes;
        if (key[0] !== value[0]) {
            throw new RangeError(`Layer "${this.name}": the key and the value need one number of positions, but have ${key[0]} and ${value[0]}.`);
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
        const [query, value = query, key = value] = inputs;
        for (const input of inputs) {
            if (!isBatch(input.shape[0]) || getDType(input.dtype).kind !== "float") {
                throw new TypeError(`Layer "${this.name}" takes float sequences with the batch dimension first, but got ${formatShape(input.shape)} of ${input.dtype}.`);
            }
        }
        const { heads, keyDim, valueDim, projections } = this;
        const steps = query.shape[1];
        const positions = key.shape[1];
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
        if (this.causal) {
            scores = ops.select(ops.constant(causalMask(steps, positions), [steps, positions], "bool"), scores, MASKED);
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
