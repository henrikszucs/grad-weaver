// BERT (Devlin et al., 2019) as transformers builds it to classify a text (BertForSequenceClassification),
// ported to GradWeaver's layers as a user porting it would, each named as transformers' module, so
// that importWeights() with { layout: "pytorch" } finds every weight (its attention as
// nn.MultiheadAttention's, as which the zoo's PyTorch side names it, python/text.py): the tokens',
// positions' and token types' embeddings added and normalized; layers of self-attention, its
// residual sum and layer normalization, a feed-forward layer of exact GELU and its residual sum
// and normalization; the pooler (the first token's vector through a tanh layer) and the
// classifier. Token ids padded with 0, at which a PaddingMask keeps every step from looking.

/**
 * The layers of a BERT that classifies texts of `steps` tokens: `width`, `layers`, `heads`,
 * `inner` (the feed-forward layers' width), `classes`, `vocabulary`, and the normalizations'
 * `epsilon`. Gives { inputs: [ids, types], output }.
 */
export function bertClassifier(gw, { steps, width, layers, heads, inner, classes, vocabulary = 30522, epsilon = 1e-12 }) {
    const L = gw.layers;
    const ids = new L.Input({ "shape": [steps], "dtype": "int32", "name": "ids" });
    const types = new L.Input({ "shape": [steps], "dtype": "int32", "name": "types" });
    const mask = new L.PaddingMask().connect(ids);
    const words = new L.Embedding({ "inputDim": vocabulary, "outputDim": width, "name": "bert.embeddings.word_embeddings" }).connect(ids);
    const placed = new L.PositionEmbedding({ "name": "bert.embeddings.position_embeddings" }).connect(words);
    const typed = new L.Embedding({ "inputDim": 2, "outputDim": width, "name": "bert.embeddings.token_type_embeddings" }).connect(types);
    let x = new L.LayerNormalization({ epsilon, "name": "bert.embeddings.LayerNorm" }).connect(new L.Add().connect(placed, typed));
    for (let layer = 0; layer < layers; layer++) {
        const name = `bert.encoder.layer.${layer}`;
        const attended = new L.MultiHeadAttention({ heads, "keyDim": width / heads, "mask": true, "name": `${name}.attention` }).connect(x, mask);
        x = new L.LayerNormalization({ epsilon, "name": `${name}.attention.output.LayerNorm` }).connect(new L.Add().connect(attended, x));
        const hidden = new L.Dense({ "units": inner, "activation": "geluExact", "name": `${name}.intermediate.dense` }).connect(x);
        const projected = new L.Dense({ "units": width, "name": `${name}.output.dense` }).connect(hidden);
        x = new L.LayerNormalization({ epsilon, "name": `${name}.output.LayerNorm` }).connect(new L.Add().connect(projected, x));
    }
    // The pooler takes the first token's vector ("[CLS]").
    const first = new L.Flatten().connect(new L.Cropping1D({ "cropping": [0, steps - 1] }).connect(x));
    const pooled = new L.Dense({ "units": width, "activation": "tanh", "name": "bert.pooler.dense" }).connect(first);
    const output = new L.Dense({ "units": classes, "name": "classifier" }).connect(pooled);
    return { "inputs": [ids, types], output };
}
