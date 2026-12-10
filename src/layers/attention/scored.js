// Attention and AdditiveAttention: attention with one head and no projections, as Keras's. Each
// step of the query weighs the positions of the value by a score of how well it fits the key
// there: their dot product (Luong et al. 2015), the attention op's with one head; or a sum of tanh
// of their sum (Bahdanau et al. 2015's additive score, without its projections, as in Keras: Dense
// layers before it make them), computed in full, [batch, steps, positions, features].

import { promote } from "../../core/dtype/index.js";
import { formatShape } from "../../core/graph/shape.js";
import { GlorotUniform, Ones } from "../../initializers/index.js";
import { allowedPairs, MASKED } from "../../ops/definitions/composite/attention.js";
import { dropValues } from "../dropout.js";
import { Layer } from "../layer.js";
import { requireBoolean } from "../options.js";
import { attend, headsMask } from "./heads.js";
import { attentionOptions, sequenceInputs, sequenceShapes } from "./inputs.js";

// The base of both: the inputs as the other attention layers take them, a query and a key of one
// number of features, and the weighing of the values by scores computed in full.
class ScoredAttention extends Layer {
    static options = ["useScale", "causal", "mask", "dropout", "seed"];

    constructor(options, { useScale }) {
        super(options);
        attentionOptions(this, options);
        this.useScale = requireBoolean(this, "useScale", options.useScale ?? useScale);
    }

    build(shapes) {
        const { query, key } = sequenceShapes(this, shapes);
        if (query[1] !== key[1]) {
            throw new RangeError(`Layer "${this.name}" scores each step of the query against each position of the key, which need one number of features, but have ${formatShape(query)} and ${formatShape(key)}.`);
        }
        this.buildScores(query[1]);
    }

    call(inputs, ops, context) {
        const { query, value, key, mask, steps, positions } = sequenceInputs(this, inputs, ops);
        // One float dtype for all three: the widest of theirs, and float32's if a scale (a float32
        // variable) multiplies.
        const dtype = [query, key, value].map((x) => x.dtype).reduce(promote, this.useScale ? "float32" : query.dtype);
        const as = (x) => (x.dtype === dtype ? x : ops.cast(x, dtype));
        return this.attention(ops, context, as(query), as(key), as(value), { mask, steps, positions });
    }

    /**
     * [batch, steps, valueFeatures]: the values weighed by softmax over the positions of
     * `scores` [batch, steps, positions], where the mask and the causal mask allow, with dropout
     * on the weights in a training pass.
     */
    weighed(ops, context, scores, value, { mask, steps, positions }) {
        const reshaped = mask === null ? null : ops.reshape(mask, [mask.shape[0], mask.shape.length === 3 ? steps : 1, positions]);
        const allowed = allowedPairs(ops, reshaped, this.causal, steps, positions);
        const hidden = allowed === null ? scores : ops.select(allowed, scores, ops.constant(MASKED, [], promote(scores.dtype, "float32")));
        let weights = ops.softmax(hidden);
        if (context.training && this.dropout > 0) {
            weights = dropValues(ops, context, weights, this.dropout, this.seed);
        }
        const mixed = ops.matmul(weights, value);
        return mixed.dtype === value.dtype ? mixed : ops.cast(mixed, value.dtype);
    }
}

// [batch, steps, positions, features]: the sum of each step of the query and each position of the
// key.
const pairSums = (ops, query, key) => ops.add(
    ops.reshape(query, [query.shape[0], query.shape[1], 1, query.shape[2]]),
    ops.reshape(key, [key.shape[0], 1, key.shape[1], key.shape[2]])
);

/**
 * Dot-product attention, as Keras's Attention. Each step of the query scores each position of the
 * key by their dot product ("dot"), or by the sum over the features of tanh of their sum
 * ("concat", times a trained number, concatScoreWeight), and takes the values weighed by softmax of
 * the scores. With `useScale`, a trained number multiplies the scores (in "concat", the sums
 * inside tanh). Connected as MultiHeadAttention is.
 */
export class Attention extends ScoredAttention {
    static typeName = "attention";
    static className = "Attention";
    static options = ["scoreMode"];

    /**
     * @param options the layer options, and
     * - useScale:  true: a trained number, starting at 1, scales the scores. Default false.
     * - scoreMode: "dot" (default) or "concat"
     * - causal, mask, dropout, seed: as MultiHeadAttention's
     */
    constructor(options = {}) {
        super(options, { "useScale": false });
        const { scoreMode = "dot" } = options;
        if (scoreMode !== "dot" && scoreMode !== "concat") {
            throw new TypeError(`Layer "${this.name}": "scoreMode" must be "dot" or "concat", but it is ${JSON.stringify(scoreMode)}.`);
        }
        this.scoreMode = scoreMode;
    }

    buildScores() {
        this.scale = this.useScale ? this.addVariable("scale", [], { "initializer": new Ones() }) : null;
        this.concatScoreWeight = this.scoreMode === "concat" ? this.addVariable("concatScoreWeight", [], { "initializer": new Ones() }) : null;
    }

    attention(ops, context, query, key, value, sizes) {
        const scale = this.scale ? ops.read(this.scale) : null;
        if (this.scoreMode === "dot") {
            // The attention op, with one head: the scale multiplies the queries, which multiplies
            // their scores.
            const oneHead = (x) => ops.reshape(x, [x.shape[0], x.shape[1], 1, x.shape[2]]);
            const queries = scale ? ops.mul(query, scale) : query;
            const mixed = attend(this, ops, context, oneHead(queries), oneHead(key), oneHead(value), headsMask(ops, sizes.mask, sizes.steps, sizes.positions));
            return ops.reshape(mixed, [mixed.shape[0], sizes.steps, value.shape[2]]);
        }
        const sums = pairSums(ops, query, key);
        const scores = ops.mul(ops.reduceSum(ops.tanh(scale ? ops.mul(sums, scale) : sums), [3]), ops.read(this.concatScoreWeight));
        return this.weighed(ops, context, scores, value, sizes);
    }
}

/**
 * Additive attention, as Keras's AdditiveAttention: each step of the query scores each position of
 * the key by sum(scale * tanh(query + key)) over the features, scale a trained vector of one
 * number per feature (with useScale, the default; else ones), and takes the values weighed by
 * softmax of the scores. Connected as MultiHeadAttention is.
 */
export class AdditiveAttention extends ScoredAttention {
    static typeName = "additiveAttention";
    static className = "AdditiveAttention";
    static options = [];

    /**
     * @param options the layer options, and
     * - useScale: true: a trained vector [features] (GlorotUniform) weighs the features of the
     *   scores. Default true.
     * - causal, mask, dropout, seed: as MultiHeadAttention's
     */
    constructor(options = {}) {
        super(options, { "useScale": true });
    }

    buildScores(features) {
        this.scale = this.useScale ? this.addVariable("scale", [features], { "initializer": new GlorotUniform() }) : null;
    }

    attention(ops, context, query, key, value, sizes) {
        const fits = ops.tanh(pairSums(ops, query, key));
        const scores = ops.reduceSum(this.scale ? ops.mul(fits, ops.read(this.scale)) : fits, [3]);
        return this.weighed(ops, context, scores, value, sizes);
    }
}
