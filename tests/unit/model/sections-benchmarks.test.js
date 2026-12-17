// Step 11 of the distribution plan: every benchmark model (tests/bench/shared/workloads.mjs) gives the same
// results bit for bit on 1, 2 and 3 CPU sections as on one resource, checkpoints included. The
// benchmarks' layers, losses and optimizers, made small (images of 8 x 8, a context of 8) and fed
// made-up samples: the networks of Dense layers (mnist, fashion-mnist, cifar10, cifar100), the
// convolutional ones (mnist-cnn, cifar10-cnn), the regression (california-housing) and the
// Transformer (shakespeare). sections.test.js has the models that cut in other ways.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { exportBytes } from "../../helpers/models.js";

const L = gw.layers;
const seeded = (seed) => ({ "kernelInitializer": new gw.initializers.HeNormal({ seed }) });

// A network of the benchmarks: a 3 x 3 convolution and 2 x 2 max pooling per filter count, then Dense layers.
function network(shape, { filters = [], hidden, outputs }) {
    const input = new L.Input({ "name": "in", shape });
    let last = input;
    filters.forEach((count, index) => {
        last = new L.Conv2D({ "name": `conv${index}`, "filters": count, "kernelSize": 3, "padding": "same", "activation": "relu", ...seeded(index + 1) }).connect(last);
        last = new L.MaxPooling2D({ "name": `pool${index}` }).connect(last);
    });
    if (filters.length > 0) {
        last = new L.Flatten({ "name": "flat" }).connect(last);
    }
    hidden.forEach((units, index) => {
        last = new L.Dense({ "name": `hidden${index}`, units, "activation": "relu", ...seeded(10 + index) }).connect(last);
    });
    return { input, "output": new L.Dense({ "name": "out", "units": outputs, ...seeded(20) }).connect(last) };
}

// shakespeare's Transformer: embeddings, causal attention blocks with a GELU feed-forward part,
// LayerNormalization before each part and residual connections, a score per character.
function transformer({ context, width, heads, blocks, characters }) {
    const input = new L.Input({ "name": "in", "shape": [context], "dtype": "int32" });
    let x = new L.PositionEmbedding({ "name": "positions" }).connect(new L.Embedding({ "name": "embed", "inputDim": characters, "outputDim": width }).connect(input));
    for (let block = 0; block < blocks; block++) {
        const attended = new L.MultiHeadAttention({ "name": `attend${block}`, heads, "keyDim": width / heads, "causal": true }).connect(new L.LayerNormalization({ "name": `norm${block}a` }).connect(x));
        x = new L.Add({ "name": `add${block}a` }).connect(x, attended);
        const hidden = new L.Dense({ "name": `wide${block}`, "units": 4 * width, "activation": "gelu", ...seeded(30 + block) }).connect(new L.LayerNormalization({ "name": `norm${block}b` }).connect(x));
        x = new L.Add({ "name": `add${block}b` }).connect(x, new L.Dense({ "name": `narrow${block}`, "units": width, ...seeded(40 + block) }).connect(hidden));
    }
    return { input, "output": new L.Dense({ "name": "scores", "units": characters, ...seeded(50) }).connect(new L.LayerNormalization({ "name": "norm" }).connect(x)) };
}

const wave = (size, seed) => Float32Array.from({ "length": size }, (_, at) => Math.sin(seed * 0.37 + at * 0.11));
const classes = (count) => (index) => Float32Array.from({ "length": count }, (_, at) => (at === index % count ? 1 : 0));

// name -> { make(), loss(), optimizer(), x(index), y(index), xShape, yShape, int }: the benchmark's model and samples.
const BENCHMARKS = {
    "mnist (and fashion-mnist)": { "make": () => network([64], { "hidden": [32], "outputs": 10 }), "xShape": [64], "yShape": [10], "y": classes(10) },
    "cifar10 (and cifar100)": { "make": () => network([48], { "hidden": [32, 16], "outputs": 10 }), "xShape": [48], "yShape": [10], "y": classes(10) },
    "mnist-cnn": { "make": () => network([8, 8, 1], { "filters": [4, 8], "hidden": [16], "outputs": 10 }), "xShape": [8, 8, 1], "yShape": [10], "y": classes(10) },
    "cifar10-cnn": { "make": () => network([8, 8, 3], { "filters": [4, 8, 8], "hidden": [16], "outputs": 10 }), "xShape": [8, 8, 3], "yShape": [10], "y": classes(10) },
    "california-housing": { "make": () => network([8], { "hidden": [16, 16], "outputs": 1 }), "xShape": [8], "yShape": [1], "y": (index) => Float32Array.of(Math.cos(index)), "loss": () => new gw.losses.MeanSquaredError({ "name": "loss" }) },
    "shakespeare": {
        "make": () => transformer({ "context": 8, "width": 8, "heads": 2, "blocks": 2, "characters": 12 }),
        "xShape": [8], "yShape": [8], "int": true,
        "x": (index) => Int32Array.from({ "length": 8 }, (_, at) => (index * 3 + at * 5) % 12),
        "y": (index) => Int32Array.from({ "length": 8 }, (_, at) => (index * 3 + (at + 1) * 5) % 12),
        "loss": () => new gw.losses.SparseSoftmaxCrossEntropy({ "name": "loss" }), "optimizer": () => new gw.optimizers.AdamW({ "learningRate": 0.003 })
    }
};

async function modelOf(benchmark, resources, distribution) {
    const { input, output } = benchmark.make();
    return gw.model.create({
        "inputs": [input], "outputs": [output], resources, distribution,
        // Named, so that the checkpoints of models made one after another name them alike.
        "losses": [benchmark.loss?.() ?? new gw.losses.SoftmaxCrossEntropy({ "name": "loss" })],
        "optimizer": benchmark.optimizer?.() ?? new gw.optimizers.Adam({ "learningRate": 0.001 })
    });
}

// Losses after two epochs (the last batch smaller), an evaluation, predictions and the checkpoint.
async function resultsOf(benchmark, model) {
    const size = benchmark.xShape.reduce((a, b) => a * b, 1);
    const dtype = benchmark.int ? { "dtype": "int32" } : {};
    const x = (index) => benchmark.x?.(index) ?? wave(size, index);
    const dataset = new gw.data.Dataset(async (index) => ({ "x": new gw.data.Tensor(x(index), benchmark.xShape, dtype), "y": new gw.data.Tensor(benchmark.y(index), benchmark.yShape, dtype) }), { "batch": 8 });
    dataset.add(...Array.from({ "length": 20 }, (_, index) => index));
    const logs = await model.fit(dataset, { "epochs": 2 });
    const evaluation = await model.evaluate(dataset);
    const probe = new gw.data.Tensor(benchmark.int ? Int32Array.from([0, 1, 2].flatMap((index) => [...x(index)])) : Float32Array.from([0, 1, 2].flatMap((index) => [...x(index)])), [3, ...benchmark.xShape], dtype);
    const predicted = await model.predict(probe);
    const result = { logs, evaluation, "predictions": await predicted.data(), "checkpoint": await exportBytes(model, { "optimizer": true }) };
    [probe, predicted].forEach((tensor) => tensor.dispose());
    return result;
}

// The layers in runs of about equal length, one per resource.
const spread = (names, resources) => Object.fromEntries(names.map((name, index) => [name, resources[Math.floor(index * resources.length / names.length)]]));

for (const [name, benchmark] of Object.entries(BENCHMARKS)) {
    test(`the ${name} benchmark's model gives the same results bit for bit on 1, 2 and 3 CPU sections, its checkpoint too`, async () => {
        const ids = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "wasm" }), await gw.backend.addResource({ "backend": "js" })];
        const whole = await modelOf(benchmark, [ids[0]]);
        const expected = await resultsOf(benchmark, whole);
        await whole.dispose();
        const probe = await modelOf(benchmark, [ids[0]], "sections");
        const { layers } = probe.distribution().resources[0];
        await probe.dispose();
        for (const count of [1, 2, 3]) {
            const model = await modelOf(benchmark, ids.slice(0, count), { "mode": "sections", "layers": spread(layers, ids.slice(0, count)) });
            assert.deepEqual(await resultsOf(benchmark, model), expected, `${count} section(s)`);
            await model.dispose();
        }
        for (const id of ids) {
            await gw.backend.removeResource(id);
        }
    });
}
