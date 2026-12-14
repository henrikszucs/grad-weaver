// GPT-2 small, as main.mjs runs it: the network built from GradWeaver's layers (createGpt2), and
// its published weights copied into it from their safetensors file (loadGpt2Weights). Both take
// `gw`, the library, as an argument, so that the repository's tests check this same code against
// PyTorch with the library's sources (tests/reference/gpt2.test.js).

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
 * The layers' names are ours; loadGpt2Weights() knows which tensors of the file each takes.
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
    // create() asks for a loss and an optimizer also where a model only predicts; these are the
    // ones to go on training it with (the optimizer's state takes memory only once it trains).
    // "generation" adds the decoding pass that generate() uses.
    return gw.model.create({
        "inputs": [input],
        "outputs": [scores],
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.00003 }),
        "resources": resource === undefined ? undefined : [resource],
        "generation": true
    });
}

// Columns `from` to `from + count` of a matrix [rows, columns] in `values`, as a tensor.
function columnsOf(gw, values, rows, from, count) {
    const columns = values.length / rows;
    const part = new Float32Array(rows * count);
    for (let row = 0; row < rows; row++) {
        part.set(values.subarray(row * columns + from, row * columns + from + count), row * count);
    }
    return new gw.data.Tensor(part, [rows, count]);
}

/**
 * Copies the weights of GPT-2's model.safetensors (`file`: its bytes, or a Blob of it) into a
 * model of createGpt2(). The file's keys are those of the PyTorch module it was saved from:
 * "wte.weight", "h.0.ln_1.weight", "h.0.attn.c_attn.weight", ...
 */
export async function loadGpt2Weights(gw, model, file) {
    const { blocks, width } = GPT2;
    const [, context] = model.summary().layers.find((layer) => layer.name === "positions").outputShapes[0];

    // What importWeights() converts by itself: the weights of layers whose work a torch.nn module
    // does in the file, here Embedding and LayerNorm. `names` says where each layer's module is.
    // "strict": false copies those and leaves the others, which the file holds in no layout that
    // importWeights() knows, to the lines below.
    const names = { "tokens": "wte", "norm": "ln_f" };
    for (let block = 0; block < blocks; block++) {
        names[`norm1_${block}`] = `h.${block}.ln_1`;
        names[`norm2_${block}`] = `h.${block}.ln_2`;
    }
    await model.importWeights(file, { "layout": "pytorch", names, "strict": false });

    // The rest by hand: readSafetensors() reads the tensors asked for, setWeights() takes tensors
    // by the weights' names (model.summary() lists them with their shapes). One block at a time,
    // so that the host never holds more than a block's weights beside the file.
    const set = async (keys, weightsOf) => {
        const { tensors } = await gw.data.readSafetensors(file, { "names": keys });
        const values = await Promise.all(keys.map((key) => tensors[key].data()));
        const weights = weightsOf(...values);
        await model.setWeights(weights);
        [...Object.values(tensors), ...Object.values(weights)].forEach((tensor) => tensor.dispose());
    };

    // The table of positions has a row for each of 1,024 positions; a shorter context takes the
    // first rows.
    await set(["wpe.weight"], (positions) => ({ "positions/positions": new gw.data.Tensor(positions.subarray(0, context * width), [context, width]) }));

    for (let block = 0; block < blocks; block++) {
        const at = (name) => `h.${block}.${name}`;
        // GPT-2's own module (Conv1D) holds a matrix as [inputs, outputs], which is how Dense
        // and MultiHeadAttention hold theirs (PyTorch's Linear holds [outputs, inputs], and
        // importWeights() would transpose). c_attn is the query, key and value projections
        // side by side, [768, 3 x 768], with their biases in one row; c_proj is the projection
        // after attention.
        await set(
            ["attn.c_attn.weight", "attn.c_attn.bias", "attn.c_proj.weight", "attn.c_proj.bias", "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias"].map(at),
            (joined, joinedBias, output, outputBias, hidden, hiddenBias, projection, projectionBias) => {
                const weights = {
                    [`attention_${block}/output/kernel`]: new gw.data.Tensor(output, [width, width]),
                    [`attention_${block}/output/bias`]: new gw.data.Tensor(outputBias, [width]),
                    [`hidden_${block}/kernel`]: new gw.data.Tensor(hidden, [width, 4 * width]),
                    [`hidden_${block}/bias`]: new gw.data.Tensor(hiddenBias, [4 * width]),
                    [`projection_${block}/kernel`]: new gw.data.Tensor(projection, [4 * width, width]),
                    [`projection_${block}/bias`]: new gw.data.Tensor(projectionBias, [width])
                };
                ["query", "key", "value"].forEach((part, index) => {
                    weights[`attention_${block}/${part}/kernel`] = columnsOf(gw, joined, width, index * width, width);
                    weights[`attention_${block}/${part}/bias`] = new gw.data.Tensor(joinedBias.subarray(index * width, (index + 1) * width), [width]);
                });
                return weights;
            }
        );
    }
}
