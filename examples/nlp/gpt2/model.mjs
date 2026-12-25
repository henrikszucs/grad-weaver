// GPT-2 small, as main.mjs runs it: the network built from GradWeaver's layers (createGpt2), and
// its published weights read into it from their safetensors file as OpenAI published it
// (loadGpt2Weights). Both take `gw`, the library, as an argument, so that the repository's tests
// check this same code against PyTorch with the library's sources (tests/reference/gpt2.test.js).

// GPT-2 small's sizes: 12 blocks of width 768 with 12 heads, 50,257 tokens, and positions for up
// to 1,024 of them.
export const GPT2 = { "blocks": 12, "width": 768, "heads": 12, "vocabulary": 50257, "positions": 1024 };

/**
 * The network, for texts of `context` tokens at most (up to 1,024): about 124 million weights.
 * Its layers are those of the Shakespeare tutorial, larger. What GPT-2 has that is new there:
 * - its last layer has no weights of its own: the score of a token is the product of the last
 *   vector with that token's row of the Embedding ("tiedTo"), so the 38 million numbers of the
 *   table are used twice;
 * - PyTorch's LayerNorm adds 1e-5 to the variance, where LayerNormalization's default is 0.001;
 * - "gelu" is the tanh form of GELU, which GPT-2 was trained with ("geluExact" is the other).
 * The layers' names are ours; loadGpt2Weights() says where in the file each one's weights are.
 */
export function createGpt2(gw, { context, resource }) {
    const L = gw.layers;
    const { blocks, width, heads, vocabulary } = GPT2;
    const normalized = (name, x) => new L.LayerNormalization({ "epsilon": 1e-5, name }).connect(x);
    const input = new L.Input({ "shape": [context], "dtype": "int32" });
    const tokens = new L.Embedding({ "inputDim": vocabulary, "outputDim": width, "name": "tokens" });
    let x = new L.PositionEmbedding({ "name": "positions" }).connect(tokens.connect(input));
    for (let block = 0; block < blocks; block++) {
        const attended = new L.MultiHeadAttention({ heads, "keyDim": width / heads, "causal": true, "name": `attention_${block}` })
            .connect(normalized(`norm1_${block}`, x));
        x = new L.Add().connect(x, attended);
        const hidden = new L.Dense({ "units": 4 * width, "activation": "gelu", "name": `hidden_${block}` }).connect(normalized(`norm2_${block}`, x));
        x = new L.Add().connect(x, new L.Dense({ "units": width, "name": `projection_${block}` }).connect(hidden));
    }
    const scores = new L.Dense({ "units": vocabulary, "tiedTo": tokens, "useBias": false, "name": "scores" }).connect(normalized("norm", x));
    // Without losses, create() makes a model that only predicts: no training step is built. (To
    // go on training it: "losses": [new gw.losses.SparseSoftmaxCrossEntropy()] and an optimizer,
    // AdamW with a small learning rate.) "generation" adds the decoding pass that generate() uses.
    return gw.model.create({
        "inputs": [input],
        "outputs": [scores],
        "resources": resource === undefined ? undefined : [resource],
        "generation": true
    });
}

/**
 * Copies the weights of GPT-2's model.safetensors (`file`: its bytes, or a Blob of it) into a
 * model of createGpt2(). The file's keys are those of the PyTorch module it was saved from:
 * "wte.weight", "h.0.ln_1.weight", "h.0.attn.c_attn.weight", ... importWeights() converts them by
 * layer type ("layout": "pytorch"), and `names` says where each layer's module is:
 * - "conv1d": GPT-2's own module for its matrices, Conv1D, holds them as [inputs, outputs], as
 *   Dense does (PyTorch's Linear holds [outputs, inputs], which importWeights() would transpose);
 * - an attention module's c_attn is the query, key and value projections side by side,
 *   [768, 3 x 768], with their biases in one row, which importWeights() cuts in three; c_proj is
 *   the projection after attention;
 * - the table of positions has a row for each of 1,024 positions: a shorter context takes the
 *   first rows;
 * - the file's masks of attention (`attn.bias`), which `causal: true` is, hold no weights.
 */
export async function loadGpt2Weights(gw, model, file) {
    const names = { "tokens": "wte", "positions": "wpe", "norm": "ln_f" };
    for (let block = 0; block < GPT2.blocks; block++) {
        const at = (name) => `h.${block}.${name}`;
        Object.assign(names, {
            [`norm1_${block}`]: at("ln_1"),
            [`attention_${block}`]: at("attn"),
            [`norm2_${block}`]: at("ln_2"),
            [`hidden_${block}`]: at("mlp.c_fc"),
            [`projection_${block}`]: at("mlp.c_proj")
        });
    }
    await model.importWeights(file, { "layout": "pytorch", names, "conv1d": true });
}
