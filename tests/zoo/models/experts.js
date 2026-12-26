// A mixture of experts (python/experts.py: a small language model of characters whose layers'
// feed-forward is Mixtral's sparse block), ported to GradWeaver's layers as a user porting it would,
// each named as the PyTorch side's module, so that importWeights() with { layout: "pytorch" } finds
// every weight: the tokens' embedding and learned positions; layers of a layer normalization,
// causal self-attention (nn.MultiheadAttention's) and its residual sum, a layer normalization and
// the block of experts and its residual sum; a last normalization and the next character's scores.
//
// The block: the router ("gate", a Dense layer without bias) scores the experts; a layer of the
// port's own (Routing) takes the softmax of the scores in float32, as Mixtral's does, the best 2
// (topK for their weights, argTopK for which they are: the compiler merges the two sorts), makes
// their weights sum to 1, and spreads them back over the experts with addAlong: [batch, steps,
// experts], zero but for the two chosen. Every expert (w1, w3 and w2: SiLU of w1's times w3's,
// through w2) runs on every token, and another layer of the port's own (Mixture) adds their
// outputs, each times its weight, in the experts' order, as Mixtral's index_add_ adds them. An
// expert a token is not routed to adds 0 times its output, so that the values and the gradients
// are those of the experts each token is routed to, computed densely: a graph of fixed shapes has
// no list of tokens per expert. Both layers work one step at a time, so that the model generates.

const made = new WeakMap();

// The port's own layers for `gw`, made once.
function classesOf(gw) {
    if (made.has(gw)) {
        return made.get(gw);
    }
    const L = gw.layers;
    const classes = {
        /**
         * The routing of Mixtral's sparse block: of the router's scores [batch, steps, experts],
         * each token's weights of its `best` experts (their softmax, in float32, made to sum to 1)
         * in their places, and 0 elsewhere: [batch, steps, experts], in the scores' dtype.
         */
        "Routing": class Routing extends L.Layer {
            static typeName = "routing";
            static stepwise = true;

            constructor({ experts, best, ...options }) {
                super(options);
                this.experts = experts;
                this.best = best;
            }

            call([scores], ops) {
                const probabilities = ops.softmax(ops.cast(scores, "float32"), -1);
                const weights = ops.topK(probabilities, this.best, -1);
                const shares = ops.div(weights, ops.reduceSum(weights, [-1], true));
                return ops.cast(ops.addAlong(shares, ops.argTopK(probabilities, this.best, -1), -1, this.experts), scores.dtype);
            }
        },
        /**
         * The experts' outputs [batch, steps, features] added, each times its weight: of the
         * routing's weights [batch, steps, experts] and one output per expert, in their order.
         */
        "Mixture": class Mixture extends L.Layer {
            static typeName = "mixture";
            static stepwise = true;

            call([weights, ...outputs], ops) {
                const shares = outputs.map((output, expert) => ops.mul(output, ops.cast(ops.slice(weights, -1, expert, 1), output.dtype)));
                return shares.reduce((sum, share) => ops.add(sum, share));
            }
        }
    };
    made.set(gw, classes);
    return classes;
}

/**
 * The layers of the mixture of experts of `steps` characters: `vocabulary`, `width`, `layers`,
 * `heads`, the experts' `inner` width, their number (`experts`), how many each token is routed to
 * (`best`), and the normalizations' `epsilon` (nn.LayerNorm's). Gives { input, output }: token ids
 * [batch, steps], the next token's scores [batch, steps, vocabulary].
 */
export function mixture(gw, { steps, vocabulary, width, layers, heads, inner, experts, best, epsilon = 1e-5 }) {
    const L = gw.layers;
    const { Routing, Mixture } = classesOf(gw);
    const normalized = (name, x) => new L.LayerNormalization({ epsilon, name }).connect(x);
    const input = new L.Input({ "shape": [steps], "dtype": "int32", "name": "ids" });
    const embedded = new L.Embedding({ "inputDim": vocabulary, "outputDim": width, "name": "embed" }).connect(input);
    let x = new L.PositionEmbedding({ "name": "positions" }).connect(embedded);
    for (let layer = 0; layer < layers; layer++) {
        const name = `layers.${layer}`;
        const attention = new L.MultiHeadAttention({ heads, "keyDim": width / heads, "causal": true, "name": `${name}.self_attn` });
        x = new L.Add().connect(x, attention.connect(normalized(`${name}.input_layernorm`, x)));
        const normal = normalized(`${name}.post_attention_layernorm`, x);
        const block = `${name}.block_sparse_moe`;
        const scores = new L.Dense({ "units": experts, "useBias": false, "name": `${block}.gate` }).connect(normal);
        const weights = new Routing({ experts, best, "name": `${block}.routing` }).connect(scores);
        const outputs = Array.from({ "length": experts }, (_, expert) => {
            const at = `${block}.experts.${expert}`;
            const gated = new L.Dense({ "units": inner, "activation": "silu", "useBias": false, "name": `${at}.w1` }).connect(normal);
            const up = new L.Dense({ "units": inner, "useBias": false, "name": `${at}.w3` }).connect(normal);
            return new L.Dense({ "units": width, "useBias": false, "name": `${at}.w2` }).connect(new L.Multiply().connect(gated, up));
        });
        x = new L.Add().connect(x, new Mixture({ "name": `${block}.mixture` }).connect(weights, ...outputs));
    }
    const output = new L.Dense({ "units": vocabulary, "useBias": false, "name": "lm_head" }).connect(normalized("norm", x));
    return { input, output };
}
