// What MultiHeadAttention and GroupQueryAttention share: projections of the query, key and value
// into heads, attention in each head, and a projection of the heads' results joined. The
// attention itself is one op (ops/definitions/composite/attention.js), or in the training pass of
// a layer with dropout attentionDropout (attention-dropout.js), which drops weights as the
// Dropout layer does. Where the key and the value have fewer heads than the query
// (GroupQueryAttention), each of theirs serves several query heads in a row, repeated before the
// op. With `rotary`, the queries and keys are rotated by their positions first (rotary.js).

import { GlorotUniform, Zeros } from "../../initializers/index.js";
import { Layer, RANDOM_STREAM, requireInitializer, requireRegularizer } from "../layer.js";
import { notStepwise, requireBoolean } from "../options.js";
import { attentionOptions, sequenceInputs, sequenceShapes } from "./inputs.js";
import { rotated, rotatedAt, rotaryOption } from "./rotary.js";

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
 * this.outputDim, null for the query's) in its constructor, and then calls sized(), which checks
 * what depends on them. Its kernels are matrices, query
 * [features, heads * keyDim], key [features, keyValueHeads * keyDim], value [features,
 * keyValueHeads * valueDim] and output [heads * valueDim, outputDim], each with a bias.
 */
export class AttentionHeads extends Layer {
    static options = ["causal", "mask", "dropout", "seed", "rotary", "useBias", "kernelInitializer", "biasInitializer", "kernelRegularizer", "biasRegularizer"];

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

    // For a subclass's constructor, once the sizes are set: the option `rotary`, null or { base }.
    sized(options) {
        this.rotary = rotaryOption(this, options.rotary, this.keyDim);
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
        const { project, perHead, repeated } = helpersOf(this, ops);
        // With rotary positions, each step and position is rotated by its number in its sequence.
        const turn = (x) => (this.rotary ? rotated(ops, x, this.rotary) : x);
        // The queries are scaled before the product, as in Keras.
        const queries = turn(perHead(ops.mul(project(query, projections.query), 1 / Math.sqrt(keyDim)), heads, keyDim));
        const keys = turn(perHead(project(key, projections.key), keyValueHeads, keyDim));
        const keyHeads = repeated(keys);
        const values = perHead(project(value, projections.value), keyValueHeads, valueDim);
        const valueHeads = repeated(values);
        // Of a causal self-attention, the keys and values are what its decoding starts from.
        context.prefill?.("key", keys);
        context.prefill?.("value", values);

        // [batch, steps, heads, valueDim]: each step's mix of the values, weighed by how well its
        // query fits each position's key.
        const mixed = attend(this, ops, context, queries, keyHeads, valueHeads, headsMask(ops, mask, steps, positions));
        return project(ops.reshape(mixed, [mixed.shape[0], steps, heads * valueDim]), projections.output);
    }

    /**
     * One step of a causal self-attention (see Layer.decode()): the step's key and value go into
     * the caches, [batch, positions, keyValueHeads, size], at context.position, and its query
     * attends to the positions up to it. With rotary positions, the step's query and key are
     * rotated by that position: the cache holds keys rotated already, as call() prefills it.
     */
    decode(inputs, ops, context) {
        if (!this.causal || this.mask || inputs.some((input) => input !== inputs[0])) {
            throw notStepwise(this, "is not a causal self-attention without a mask, the only kind that works one step at a time");
        }
        const { "query": x } = sequenceInputs(this, inputs, ops);
        const { heads, keyValueHeads, keyDim, valueDim, projections } = this;
        const { project, perHead, repeated } = helpersOf(this, ops);
        const { position, length } = context;
        // [1, positions, 1, 1]: each position's number, and the one of this step.
        const numbers = ops.constant(Int32Array.from({ length }, (_, index) => index), [1, length, 1, 1], "int32");
        const here = ops.equal(numbers, position);
        const turn = (step) => (this.rotary ? rotatedAt(ops, step, position, length, this.rotary) : step);
        const cached = (name, size, projection, placed = (step) => step) => {
            const step = placed(perHead(project(x, projection), keyValueHeads, size));
            const cache = ops.select(here, step, context.state(name, [length, keyValueHeads, size], step.dtype));
            context.setState(name, cache);
            return cache;
        };
        const queries = turn(perHead(ops.mul(project(x, projections.query), 1 / Math.sqrt(keyDim)), heads, keyDim));
        const keys = cached("key", keyDim, projections.key, turn);
        const values = cached("value", valueDim, projections.value);
        // The positions up to this step's: [1, 1, 1, positions].
        const allowed = ops.logicalNot(ops.greater(ops.reshape(numbers, [1, 1, 1, length]), position));
        const mixed = ops.attention(queries, repeated(keys), repeated(values), allowed, false);
        return project(ops.reshape(mixed, [mixed.shape[0], 1, heads * valueDim]), projections.output);
    }
}

// What call() and decode() share: the projections, a sequence's parts per head, and the key and
// value heads repeated for the query heads.
function helpersOf({ heads, keyValueHeads }, ops) {
    return {
        "project": (x, { kernel, bias }) => {
            const product = ops.matmul(x, ops.read(kernel));
            return bias ? ops.add(product, ops.read(bias)) : product;
        },
        // [batch, length, count * size] -> [batch, length, count, size]: the same values in order.
        "perHead": (x, count, size) => ops.reshape(x, [x.shape[0], x.shape[1], count, size]),
        // [batch, length, keyValueHeads, size] -> [batch, length, heads, size]: each head repeated
        // for the query heads it serves, in a row (Keras's repeat along the heads).
        "repeated": (x) => {
            if (keyValueHeads === heads) {
                return x;
            }
            const [batch, length, , size] = x.shape;
            const shared = ops.reshape(x, [batch, length, keyValueHeads, 1, size]);
            return ops.reshape(ops.broadcastTo(shared, [batch, length, keyValueHeads, heads / keyValueHeads, size]), [batch, length, heads, size]);
        }
    };
}
