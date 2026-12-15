// The models that the tests of a "wasm" device beyond one WebAssembly memory train
// (wasm-memories.test.js: values in several memories; wasm-outside.test.js: values larger than
// a memory), and how they make a device's memories small.

import gw from "../../../src/index.js";
import { setMemoryPages } from "../../../src/backend/wasm/memory.js";
import { VALUES } from "../../../src/core/tensor/index.js";

const L = gw.layers;

// Memories of `pages` pages at most, for what `make()` makes, which is waited for (a resource's
// device is made after its threads have started).
export async function withPages(pages, make) {
    setMemoryPages(pages);
    try {
        return await make();
    } finally {
        setMemoryPages();
    }
}

// An image model: convolutions with a bias, batch normalization, max pooling, a mean, Dense.
export function imageModel(resource) {
    const input = new L.Input({ "shape": [12, 12, 3] });
    let x = new L.Conv2D({ "filters": 8, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
    x = new L.BatchNormalization().connect(x);
    x = new L.MaxPooling2D({ "poolSize": 2 }).connect(x);
    x = new L.Conv2D({ "filters": 24, "kernelSize": 3, "padding": "same" }).connect(x);
    x = new L.GlobalAveragePooling2D().connect(x);
    x = new L.Dense({ "units": 64, "activation": "tanh" }).connect(x);
    const output = new L.Dense({ "units": 4 }).connect(x);
    return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), "resources": [resource] });
}

export const imageSample = (index) => ({
    "x": new gw.data.Tensor(Float32Array.from({ "length": 12 * 12 * 3 }, (_, k) => Math.sin(index * 1.3 + k * 0.37)), [12, 12, 3]),
    "y": new gw.data.Tensor([0, 1, 2, 3].map((k) => Math.cos(index + k)), [4])
});

// A language model: a table of tokens, positions, attention, layer normalization, Dense, the
// scores from the table (tied).
export function textModel(resource) {
    const input = new L.Input({ "shape": [24], "dtype": "int32" });
    const tokens = new L.Embedding({ "inputDim": 61, "outputDim": 32 });
    let x = new L.PositionEmbedding().connect(tokens.connect(input));
    const attended = new L.MultiHeadAttention({ "heads": 4, "keyDim": 8, "causal": true }).connect(new L.LayerNormalization().connect(x));
    x = new L.Add().connect(x, attended);
    const hidden = new L.Dense({ "units": 64, "activation": "gelu" }).connect(new L.LayerNormalization().connect(x));
    x = new L.Add().connect(x, new L.Dense({ "units": 32 }).connect(hidden));
    const scores = new L.Dense({ "units": 61, "tiedTo": tokens, "useBias": false }).connect(x);
    return gw.model.create({ "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01 }), "resources": [resource] });
}

export function textSample(index) {
    const made = Int32Array.from({ "length": 25 }, (_, k) => (index * 31 + k * 7 + 3) % 61);
    return { "x": new gw.data.Tensor(made.slice(0, 24), [24], { "dtype": "int32" }), "y": new gw.data.Tensor(made.slice(1), [24], { "dtype": "int32" }) };
}

// Trains a model for three epochs of two batches of `batch` on a resource, predicts a batch, and returns
// the predictions and every weight as typed arrays, [[name, values]] in the model's order (a
// layer's name counts the layers made before it, so the names of two models differ).
export async function trained(create, sample, resource, batch = 8) {
    const model = await create(resource);
    const dataset = new gw.data.Dataset(async (index) => sample(index), { batch });
    dataset.add(...Array.from({ "length": 2 * batch }, (_, index) => index));
    await model.fit(dataset, { "epochs": 3 });
    const samples = [0, 1, 2, 3, 4].map((index) => sample(index + 20).x);
    const fed = new gw.data.Tensor(samples.flatMap((tensor) => [...tensor[VALUES]]), [5, ...samples[0].shape], { "dtype": samples[0].dtype });
    const prediction = await model.predict(fed);
    const weights = await model.getWeights();
    const results = [["prediction", prediction[VALUES].slice()], ...Object.entries(weights).map(([name, tensor]) => [name, tensor[VALUES].slice()])];
    [prediction, fed, ...samples, ...Object.values(weights)].forEach((tensor) => tensor.dispose());
    dataset.dispose();
    await model.dispose();
    return results;
}
