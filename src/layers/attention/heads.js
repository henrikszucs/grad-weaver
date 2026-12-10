// What MultiHeadAttention and GroupQueryAttention share: projections of the query, key and value
// into heads, attention in each head, and a projection of the heads' results joined. The
// attention itself is one op (ops/definitions/composite/attention.js), or in the training pass of
// a layer with dropout attentionDropout (attention-dropout.js), which drops weights as the
// Dropout layer does. Where the key and the value have fewer heads than the query
// (GroupQueryAttention), each of theirs serves several query heads in a row, repeated before the
// op.

import { GlorotUniform, Zeros } from "../../initializers/index.js";
import { Layer, RANDOM_STREAM, requireInitializer, requireRegularizer } from "../layer.js";
import { requireBoolean } from "../options.js";
import { attentionOptions, sequenceInputs, sequenceShapes } from "./inputs.js";

/**
 * [batch, steps, heads, valueDim]: attention of queries, keys and values [batch, length, heads,
 * size], with `allowed` (bools that broadcast to the scores [batch, heads, steps, positions], or
 * null) and the layer's causal mask: the attention op, or in a training pass with dropout
 * attentionDropout, which draws from the layer's next random stream.
 */
export function attend(layer, ops, context, queries, keys, values, allowed) {
    if (context.training && layer.dropout > 0) {
        const { step, seed, stream } = context[RANDOM_STREAM]({ "seed": layer.seed });
        return ops.attentionDropout(queries, keys, values, allowed, step, layer.causal, layer.dropout, seed, stream);
    }
    return ops.attention(queries, keys, values, allowed, layer.causal);
}

/**
 * A mask of bools [batch, positions] or [batch, steps, positions] (see sequenceInputs()) as one
 * that broadcasts to the scores [batch, heads, steps, positions], or null.
 */
export function headsMask(ops, mask, steps, positions) {
    return mask === null ? null : ops.reshape(mask, [mask.shape[0], 1, mask.shape.length === 3 ? steps : 1, positions]);
}

/**
 * The base of the attention layers with heads of their own: it reads the options they share, and
 * a subclass sets the sizes (this.heads, this.keyValueHeads, this.keyDim, this.valueDim and
 * this.outputDim, null for the query's) in its constructor. Its kernels are matrices, query
 * [features, heads * keyDim], key [features, keyValueHeads * keyDim], value [features,
 * keyValueHeads * valueDim] and output [heads * valueDim, outputDim], each with a bias.
 */
export class AttentionHeads extends Layer {
    static options = ["causal", "mask", "dropout", "seed", "useBias", "kernelInitializer", "biasInitializer", "kernelRegularizer", "biasRegularizer"];

    constructor(options = {}) {
        super(options);
        const { useBias = true, kernelInitializer = new GlorotUniform(), biasInitializer = new Zeros() } = options;
        attentionOptions(this, options);
        this.useBias = requireBoolean(this, "useBias", useBias);
        this.kernelInitializer = requireInitializer(this, "kernelInitializer", kernelInitializer, "GlorotUniform");
        this.biasInitializer = requireInitializer(this, "biasInitializer", biasInitializer, "Zeros");
        this.kernelRegularizer = requireRegularizer(this, "kernelRegularizer", options.kernelRegularizer);
        this.biasRegularizer = requireRegularizer(this, "biasRegularizer", options.biasRegularizer);
    }

    build(shapes) {
        const { query, value, key } = sequenceShapes(this, shapes);
        const projection = (name, inputs, units) => ({
            "kernel": this.addVariable(`${name}/kernel`, [inputs, units], { "initializer": this.kernelInitializer, "regularizer": this.kernelRegularizer }),
            "bias": this.useBias ? this.addVariable(`${name}/bias`, [units], { "initializer": this.biasInitializer, "regularizer": this.biasRegularizer }) : null
        });
        this.projections = {
            "query": projection("query", query[1], this.heads * this.keyDim),
            "key": projection("key", key[1], this.keyValueHeads * this.keyDim),
            "value": projection("value", value[1], this.keyValueHeads * this.valueDim),
            "output": projection("output", this.heads * this.valueDim, this.outputDim ?? query[1])
        };
    }

    call(inputs, ops, context) {
        const { query, value, key, mask, steps, positions } = sequenceInputs(this, inputs, ops);
        const { heads, keyValueHeads, keyDim, valueDim, projections } = this;
        const project = (x, { kernel, bias }) => {
            const product = ops.matmul(x, ops.read(kernel));
            return bias ? ops.add(product, ops.read(bias)) : product;
        };
        // [batch, length, count * size] -> [batch, length, count, size]: the same values in order.
        const perHead = (x, count, size) => ops.reshape(x, [x.shape[0], x.shape[1], count, size]);
        // [batch, length, keyValueHeads, size] -> [batch, length, heads, size]: each head repeated
        // for the query heads it serves, in a row (Keras's repeat along the heads).
        const repeated = (x) => {
            if (keyValueHeads === heads) {
                return x;
            }
            const [batch, length, , size] = x.shape;
            const shared = ops.reshape(x, [batch, length, keyValueHeads, 1, size]);
            return ops.reshape(ops.broadcastTo(shared, [batch, length, keyValueHeads, heads / keyValueHeads, size]), [batch, length, heads, size]);
        };

        // The queries are scaled before the product, as in Keras.
        const queries = perHead(ops.mul(project(query, projections.query), 1 / Math.sqrt(keyDim)), heads, keyDim);
        const keys = repeated(perHead(project(key, projections.key), keyValueHeads, keyDim));
        const values = repeated(perHead(project(value, projections.value), keyValueHeads, valueDim));

        // [batch, steps, heads, valueDim]: each step's mix of the values, weighed by how well its
        // query fits each position's key.
        const mixed = attend(this, ops, context, queries, keys, values, headsMask(ops, mask, steps, positions));
        return project(ops.reshape(mixed, [mixed.shape[0], steps, heads * valueDim]), projections.output);
    }
}
