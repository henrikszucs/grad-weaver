// The zoo's translator (python/translation.py: torch.nn.Transformer with embeddings, learned
// positions and a head), ported to GradWeaver's layers as a user porting it would, each named as
// the PyTorch module, so that importWeights() with { layout: "pytorch" } finds every weight: the
// encoder's layers (self-attention masked by the source's padding, its residual sum and layer
// normalization; a feed-forward layer of ReLU, its residual sum and normalization) and its last
// normalization; the decoder's (causal self-attention masked by the target's padding, attention
// to the encoder's output masked by the source's padding, a feed-forward layer, each with its
// residual sum and normalization) and its last normalization; the head. Post-norm, as PyTorch's.

/**
 * A translator of `sourceVocabulary` tokens into `targetVocabulary`, of `sourceSteps` and
 * `targetSteps`: `width`, `heads`, `layers` of each side, `feedforward`. Gives { inputs: [source,
 * target], output }: the scores of each step's next target token.
 */
export function translator(gw, { sourceVocabulary, targetVocabulary, sourceSteps, targetSteps, width, heads, layers, feedforward, epsilon = 1e-5 }) {
    const L = gw.layers;
    const normalized = (name, a, b) => new L.LayerNormalization({ epsilon, name }).connect(new L.Add().connect(a, b));
    const feedForward = (name, x) => new L.Dense({ "units": width, "name": `${name}.linear2` }).connect(new L.Dense({ "units": feedforward, "activation": "relu", "name": `${name}.linear1` }).connect(x));
    const attention = (name, options) => new L.MultiHeadAttention({ heads, "keyDim": width / heads, "mask": true, name, ...options });
    const source = new L.Input({ "shape": [sourceSteps], "dtype": "int32", "name": "source" });
    const target = new L.Input({ "shape": [targetSteps], "dtype": "int32", "name": "target" });
    const sourceMask = new L.PaddingMask().connect(source);
    const targetMask = new L.PaddingMask().connect(target);
    let x = new L.PositionEmbedding({ "name": "source_positions" }).connect(new L.Embedding({ "inputDim": sourceVocabulary, "outputDim": width, "name": "source_embedding" }).connect(source));
    for (let layer = 0; layer < layers; layer++) {
        const name = `transformer.encoder.layers.${layer}`;
        x = normalized(`${name}.norm1`, x, attention(`${name}.self_attn`).connect(x, sourceMask));
        x = normalized(`${name}.norm2`, x, feedForward(name, x));
    }
    const memory = new L.LayerNormalization({ epsilon, "name": "transformer.encoder.norm" }).connect(x);
    let y = new L.PositionEmbedding({ "name": "target_positions" }).connect(new L.Embedding({ "inputDim": targetVocabulary, "outputDim": width, "name": "target_embedding" }).connect(target));
    for (let layer = 0; layer < layers; layer++) {
        const name = `transformer.decoder.layers.${layer}`;
        y = normalized(`${name}.norm1`, y, attention(`${name}.self_attn`, { "causal": true }).connect(y, targetMask));
        y = normalized(`${name}.norm2`, y, attention(`${name}.multihead_attn`).connect(y, memory, sourceMask));
        y = normalized(`${name}.norm3`, y, feedForward(name, y));
    }
    const decoded = new L.LayerNormalization({ epsilon, "name": "transformer.decoder.norm" }).connect(y);
    return { "inputs": [source, target], "output": new L.Dense({ "units": targetVocabulary, "name": "head" }).connect(decoded) };
}
