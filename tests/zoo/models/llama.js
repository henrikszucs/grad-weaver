// Llama (Touvron et al., 2023) as transformers builds it to write text (LlamaForCausalLM), the
// architecture of SmolLM, ported to GradWeaver's layers as a user porting it would, each named as
// transformers' module, so that importWeights() with { layout: "pytorch" } finds every weight: the
// tokens' embedding; layers of an RMS normalization, causal grouped-query attention with rotary
// positions and no biases, and its residual sum, an RMS normalization, a feed-forward layer of
// SwiGLU (a SiLU gate times a projection up, projected down, no biases) and its residual sum; a
// last normalization, and the scores of the next token from the embedding's table, tied.

/**
 * The layers of a Llama of `steps` tokens: `width`, `layers`, `heads` (of queries), `keyValueHeads`,
 * `inner` (the feed-forward layers' width), `vocabulary`, the normalizations' `epsilon` and the
 * rotary positions' `base` (SmolLM-135M's by default). Gives { input, output }: token ids [batch,
 * steps], the next token's scores [batch, steps, vocabulary].
 */
export function llama(gw, { steps, width = 576, layers = 30, heads = 9, keyValueHeads = 3, inner = 1536, vocabulary = 49152, epsilon = 1e-5, base = 10000 }) {
    const L = gw.layers;
    const normalized = (name, x) => new L.RMSNormalization({ epsilon, name }).connect(x);
    const input = new L.Input({ "shape": [steps], "dtype": "int32", "name": "ids" });
    const tokens = new L.Embedding({ "inputDim": vocabulary, "outputDim": width, "name": "model.embed_tokens" });
    let x = tokens.connect(input);
    for (let layer = 0; layer < layers; layer++) {
        const name = `model.layers.${layer}`;
        const attention = new L.GroupQueryAttention({
            "headDim": width / heads, "queryHeads": heads, keyValueHeads, "causal": true, "rotary": { base }, "useBias": false, "name": `${name}.self_attn`
        });
        x = new L.Add().connect(x, attention.connect(normalized(`${name}.input_layernorm`, x)));
        const normal = normalized(`${name}.post_attention_layernorm`, x);
        const gate = new L.Dense({ "units": inner, "activation": "silu", "useBias": false, "name": `${name}.mlp.gate_proj` }).connect(normal);
        const up = new L.Dense({ "units": inner, "useBias": false, "name": `${name}.mlp.up_proj` }).connect(normal);
        const down = new L.Dense({ "units": width, "useBias": false, "name": `${name}.mlp.down_proj` }).connect(new L.Multiply().connect(gate, up));
        x = new L.Add().connect(x, down);
    }
    const output = new L.Dense({ "units": vocabulary, "tiedTo": tokens, "useBias": false, "name": "lm_head" }).connect(normalized("model.norm", x));
    return { input, output };
}
