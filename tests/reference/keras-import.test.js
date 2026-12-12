// The script of the website's page "Import from TensorFlow" (docs/website/pages/docs/import/
// tensorflow.html), run as it is written there: a Keras model with random weights, written as
// safetensors by the script, loaded by importWeights() into the same model built in GradWeaver,
// must give Keras's outputs within float32 precision. Its layers are those whose names or shapes
// the script changes: attention, a bidirectional LSTM, a GRU, the normalizations, the depthwise
// and separable convolutions. Skipped where no Python has Keras and TensorFlow, as on CI, which
// does not install them.

import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { assertClose } from "../helpers/helpers.js";
import { findPython } from "../helpers/python.js";
import { numbers } from "../helpers/recurrent-reference.js";

const { "python": PYTHON, problem } = findPython(["keras", "tensorflow"], "tensorflow");

// The page's script, up to the lines that load a model of the reader's: its two functions.
function documentedScript() {
    const page = readFileSync(new URL("../../docs/website/pages/docs/import/tensorflow.html", import.meta.url), "utf8");
    const block = page.match(/<pre><code class="language-python">([\s\S]*?)<\/code><\/pre>/)[1];
    const text = block.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, "\"").replace(/&amp;/g, "&");
    return text.slice(0, text.indexOf("model = keras.saving.load_model"));
}

// Builds the model, gives every weight random values (running variances positive), writes them
// with the page's functions, and prints the model's outputs.
const RUN = `
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
inputs = json.load(open(sys.argv[1]))
layers = keras.layers
x = keras.Input((5, 4))
attended = layers.MultiHeadAttention(2, 3, name="mha")(x, x)
both = layers.Bidirectional(layers.LSTM(3, return_sequences=True, name="lstm"), name="both")(attended)
normalized = layers.BatchNormalization(name="norm")(both)
last = layers.GRU(2, name="gru")(normalized)
scores = layers.Dense(2, name="scores")(layers.LayerNormalization(name="layer_norm")(last))
image = keras.Input((6, 6, 2))
spread = layers.DepthwiseConv2D(3, depth_multiplier=2, name="depthwise")(image)
mixed = layers.Conv2D(2, 1, name="conv")(layers.SeparableConv2D(3, 2, name="separable")(spread))
tokens = keras.Input((4,), dtype="int32")
embedded = layers.GroupNormalization(groups=1, name="group_norm")(layers.Embedding(10, 3, name="embedding")(tokens))
model = keras.Model([x, image, tokens], [scores, mixed, embedded])
random = np.random.default_rng(0)
for weight in model.weights:
    low = 0.5 if weight.path.endswith("moving_variance") else None
    weight.assign(random.uniform(0.5, 2, weight.shape) if low else random.normal(0, 0.5, weight.shape))
save_safetensors(gradweaver_weights(model), sys.argv[2])
given = [np.array(inputs[0], dtype="float32").reshape(2, 5, 4), np.array(inputs[1], dtype="float32").reshape(2, 6, 6, 2), np.array(inputs[2], dtype="int32").reshape(2, 4)]
print(json.dumps([np.asarray(output).flatten().tolist() for output in model(given)]))
`;

function ourModel() {
    const L = gw.layers;
    const x = new L.Input({ "shape": [5, 4] });
    const attended = new L.MultiHeadAttention({ "heads": 2, "keyDim": 3, "name": "mha" }).connect(x);
    const both = new L.Bidirectional({ "layer": new L.LSTM({ "units": 3, "returnSequences": true, "name": "lstm" }), "name": "both" }).connect(attended);
    const last = new L.GRU({ "units": 2, "name": "gru" }).connect(new L.BatchNormalization({ "name": "norm" }).connect(both));
    const scores = new L.Dense({ "units": 2, "name": "scores" }).connect(new L.LayerNormalization({ "name": "layer_norm" }).connect(last));
    const image = new L.Input({ "shape": [6, 6, 2] });
    const spread = new L.DepthwiseConv2D({ "kernelSize": 3, "depthMultiplier": 2, "name": "depthwise" }).connect(image);
    const mixed = new L.Conv2D({ "filters": 2, "kernelSize": 1, "name": "conv" }).connect(new L.SeparableConv2D({ "filters": 3, "kernelSize": 2, "name": "separable" }).connect(spread));
    const tokens = new L.Input({ "shape": [4], "dtype": "int32" });
    const embedded = new L.GroupNormalization({ "groups": 1, "name": "group_norm" }).connect(new L.Embedding({ "inputDim": 10, "outputDim": 3, "name": "embedding" }).connect(tokens));
    const losses = [0, 1, 2].map(() => new gw.losses.MeanSquaredError());
    return gw.model.create({ "inputs": [x, image, tokens], "outputs": [scores, mixed, embedded], losses, "optimizer": new gw.optimizers.SGD() });
}

test("the Keras script of the website writes weights that importWeights() takes as they are", { "skip": problem ?? false }, async () => {
    const inputs = [numbers(40, 1), numbers(144, 2), numbers(8, 3).map((value) => Math.floor((value + 1) * 5) % 10)];
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-keras-import-"));
    let outputs;
    let file;
    try {
        writeFileSync(join(folder, "inputs.json"), JSON.stringify(inputs));
        writeFileSync(join(folder, "run.py"), documentedScript() + RUN);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), join(folder, "inputs.json"), join(folder, "model.safetensors")], { "encoding": "utf8", "timeout": 300000 });
        if (run.status !== 0) {
            throw new Error(`Keras failed:\n${run.stderr}`);
        }
        outputs = JSON.parse(run.stdout.trim().split("\n").at(-1));
        file = new Uint8Array(readFileSync(join(folder, "model.safetensors")));
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
    const model = await ourModel();
    await model.importWeights(file);
    const tensors = [new gw.data.Tensor(inputs[0], [2, 5, 4]), new gw.data.Tensor(inputs[1], [2, 6, 6, 2]), new gw.data.Tensor(Int32Array.from(inputs[2]), [2, 4], { "dtype": "int32" })];
    const predicted = await model.predict(tensors);
    for (const [index, tensor] of predicted.entries()) {
        assertClose(Array.from(await tensor.data()), outputs[index], 1e-4);
    }
    [...tensors, ...predicted].forEach((tensor) => tensor.dispose());
    model.dispose();
});
