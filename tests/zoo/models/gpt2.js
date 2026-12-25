// GPT-2 (Radford et al., 2019) as transformers builds it to write text (GPT2LMHeadModel), ported to
// GradWeaver's layers as a user porting it would, each named as transformers' module, so that
// importWeights() with { layout: "pytorch", conv1d: true } finds every weight as published (its
// attention's c_attn and c_proj, and its Conv1D modules, which hold [in, out] as a Dense layer's
// kernel does, python/text.py): the tokens' and positions' embeddings added; blocks of a layer
// normalization, causal self-attention and its residual sum, a layer normalization, a feed-forward
// layer of GELU (its tanh form) and its residual sum; a last normalization, and the scores of the
// next token from the token embedding's table, tied. As examples/nlp/gpt2/ builds it, under
// transformers' names.

/**
 * The layers of a GPT-2 of `steps` tokens: `width`, `layers`, `heads`, `vocabulary` (GPT-2 small's
 * by default) and the normalizations' `epsilon`. Gives { input, output }: token ids [batch, steps],
 * the next token's scores [batch, steps, vocabulary].
 */
export function gpt2(gw, { steps, width = 768, layers = 12, heads = 12, vocabulary = 50257, epsilon = 1e-5 }) {
    const L = gw.layers;
    const normalized = (name, x) => new L.LayerNormalization({ epsilon, name }).connect(x);
    const input = new L.Input({ "shape": [steps], "dtype": "int32", "name": "ids" });
    const tokens = new L.Embedding({ "inputDim": vocabulary, "outputDim": width, "name": "transformer.wte" });
    let x = new L.PositionEmbedding({ "name": "transformer.wpe" }).connect(tokens.connect(input));
    for (let layer = 0; layer < layers; layer++) {
        const name = `transformer.h.${layer}`;
        const attended = new L.MultiHeadAttention({ heads, "keyDim": width / heads, "causal": true, "name": `${name}.attn` }).connect(normalized(`${name}.ln_1`, x));
        x = new L.Add().connect(x, attended);
        const hidden = new L.Dense({ "units": 4 * width, "activation": "gelu", "name": `${name}.mlp.c_fc` }).connect(normalized(`${name}.ln_2`, x));
        x = new L.Add().connect(x, new L.Dense({ "units": width, "name": `${name}.mlp.c_proj` }).connect(hidden));
    }
    const output = new L.Dense({ "units": vocabulary, "tiedTo": tokens, "useBias": false, "name": "lm_head" }).connect(normalized("transformer.ln_f", x));
    return { input, output };
}
