// GPU cases: models that train on the GPU as on the CPU (convolutional networks, classifiers,
// the reshaping, merging, activation, normalization and noise layers and TimeDistributed, layer
// scale, class tokens and stochastic depth, the convolution layers of one, two and three axes, the
// recurrent layers, Transformers and the attention variants, the README model, also with each
// optimizer, a model with each regression loss, layers of narrow dtypes and the diagnostics of
// what of them runs widened or on the host),
// saving and loading them; the metrics of classes; losses with weights; regularizers; weights read
// and set back; phases, averages, a shared BatchNormalization and weights in PyTorch's layout;
// a residual network and a small Transformer trained in float32, bfloat16 and float16, on the
// matrix units where the device has them; and how training uses the GPU: loading the next batch
// while a step runs, steps that follow each other, round after round of batch sizes on the same
// memory of the GPU, and removing the resource during fit().

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/registry.js";
import { summarize } from "../../../src/core/compiler/diagnostics.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { Tensor } from "../../../src/core/tensor/index.js";
import { caseList, check, same, rejects, agree, gpuBackend, newGraph } from "./checks.js";
import { accumulatedTrainingAgrees } from "../../helpers/accumulated-models.js";
import { generationAgrees, rotaryTrainingAgrees } from "../../helpers/generation-models.js";
import { countedMemory } from "../../helpers/held-memory.js";
import { classMetricsAgree } from "../../helpers/metric-models.js";
import { mixedTrainingAgrees } from "../../helpers/mixed-precision-models.js";
import { pytorchImportAgrees } from "../../helpers/file-models.js";
import { arrayDataset, classSamples, classTarget, CLASSIFICATION_LOSSES, exportBytes, waveSamples } from "../../helpers/models.js";
import { onnxTrainingAgrees } from "../../helpers/onnx-models.js";
import { averagesAgree, phasesAgree, sharedNormAgrees } from "../../helpers/phased-models.js";
import { regularizedTrainingAgrees } from "../../helpers/regularized-models.js";
import { bestWeightsRestored } from "../../helpers/watched-models.js";
import { weightsSetBack } from "../../helpers/weight-models.js";
import { weightedTrainingAgrees } from "../../helpers/weighted-models.js";

export const { cases, add } = caseList();

add("a convolutional network with pooling trains on the GPU as on the CPU", async () => {
    const random = new Random(13, "images");
    // Is the bright square in the top half or the bottom half of an 8 x 8 image?
    const samples = Array.from({ "length": 64 }, () => {
        const row = random.below(7);
        const column = random.below(7);
        const pixels = Array.from({ "length": 64 }, () => random.uniform() * 0.2);
        for (const [dy, dx] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
            pixels[(row + dy) * 8 + column + dx] = 1;
        }
        return { pixels, "label": row < 3 ? [1, 0] : [0, 1] };
    });
    const train = async (resource) => {
        const input = new gw.layers.Input({ "shape": [8, 8, 1] });
        const first = new gw.layers.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const pooled = new gw.layers.MaxPooling2D().connect(first);
        const second = new gw.layers.Conv2D({ "filters": 6, "kernelSize": 3, "strides": 1, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(pooled);
        const averaged = new gw.layers.GlobalAveragePooling2D().connect(second);
        const scores = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(averaged);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [scores],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "metrics": [new gw.metrics.CategoricalAccuracy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async ({ pixels, label }) => ({ "x": new Tensor(pixels, [8, 8, 1]), "y": new Tensor(label, [2]) }), { "batch": 16 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 4 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `loss of epoch ${index}`);
    });
    // The second layer's image has 4 channels: its gradient is computed directly.
    const kernels = new Set(trained.model.plan().nodes.map((node) => node.kernel));
    for (const name of [`${gpuBackend.name}.conv2dBias.tiled`, `${gpuBackend.name}.conv2dTranspose.direct`, `${gpuBackend.name}.conv2dKernelGradient.tiled`, `${gpuBackend.name}.reduceMax.generated`]) {
        check(kernels.has(name), `${name} runs on the GPU`);
    }
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

add("softmax cross-entropy, binary cross-entropy and their metrics train on the GPU as on the CPU", async () => {
    const random = new Random(2, "classes");
    // The class is the largest of the first 4 inputs; the flag is whether the fifth is above 0.5.
    const samples = Array.from({ "length": 100 }, () => {
        const x = Array.from({ "length": 8 }, () => random.uniform());
        const best = x.slice(0, 4).indexOf(Math.max(...x.slice(0, 4)));
        return { x, "classes": [0, 1, 2, 3].map((index) => (index === best ? 1 : 0)), "flag": [x[4] > 0.5 ? 1 : 0] };
    });
    const train = async (resource) => {
        const input = new gw.layers.Input({ "shape": [8] });
        const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(input);
        const scores = new gw.layers.Dense({ "units": 4, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 4 }) }).connect(hidden);
        const flag = new gw.layers.Dense({ "units": 1, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 5 }) }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [scores, flag],
            "losses": [new gw.losses.SoftmaxCrossEntropy(), new gw.losses.BinaryCrossEntropy()],
            "metrics": [new gw.metrics.CategoricalAccuracy({ "output": 0 }), new gw.metrics.MeanAbsoluteError({ "output": 0 }), new gw.metrics.BinaryAccuracy({ "output": 1 })],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({
            "x": new Tensor(sample.x, [8]),
            "y": [new Tensor(sample.classes, [4]), new Tensor(sample.flag, [1])]
        }), { "batch": 20 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 3 });
        const evaluation = await model.evaluate(dataset);
        return { model, history, evaluation };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    // The losses agree within float32 precision. An accuracy may differ by a sample whose two
    // best scores are nearly equal; there are 100 samples.
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `losses of epoch ${index}`);
        agree(epoch.metrics.train.slice(1, 2), reference.history[index].metrics.train.slice(1, 2), "float64", 1e-4, `mean absolute error of epoch ${index}`);
        [0, 2].forEach((metric) => check(Math.abs(epoch.metrics.train[metric] - reference.history[index].metrics.train[metric]) <= 0.02, `accuracy ${metric} of epoch ${index}`));
    });
    agree(trained.evaluation.losses, reference.evaluation.losses, "float64", 1e-4, "evaluated losses");
    check(trained.model.plan().nodes.some((node) => node.kernel === `${gpuBackend.name}.reduceMax.generated`), "softmax's largest value is taken on the GPU");
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

add("class numbers as targets, with padding, train on the GPU as on the CPU", async () => {
    const random = new Random(21, "class numbers");
    // Five positions per sample; the class of a position is that of its largest input, and the
    // last positions of some samples are padding (-1).
    const samples = Array.from({ "length": 64 }, () => {
        const x = Array.from({ "length": 20 }, () => random.normal());
        const length = 2 + random.below(4);
        const y = Array.from({ "length": 5 }, (_, position) => {
            const row = x.slice(position * 4, position * 4 + 4);
            return position < length ? row.indexOf(Math.max(...row)) : -1;
        });
        return { x, y };
    });
    const train = async (resource) => {
        const steps = new gw.layers.Input({ "shape": [5, 4] });
        const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(steps);
        const scores = new gw.layers.Dense({ "units": 4, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [steps],
            "outputs": [scores],
            "losses": [new gw.losses.SparseSoftmaxCrossEntropy({ "ignoreClass": -1 })],
            "metrics": [new gw.metrics.SparseCategoricalAccuracy({ "ignoreClass": -1 })],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({ "x": new Tensor(sample.x, [5, 4]), "y": new Tensor(sample.y, [5], { "dtype": "int32" }) }), { "batch": 16 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 5 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `loss of epoch ${index}`);
        // Within a few answers: float32 on the GPU may tip a score that is close to another.
        agree(epoch.metrics.train, reference.history[index].metrics.train, "float64", 0.03, `accuracy of epoch ${index}`);
    });
    check(trained.history.at(-1).metrics.train[0] > trained.history[0].metrics.train[0], "the accuracy rises");
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

add("the metrics of classes count on the GPU what they count on the CPU", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const measured = await classMetricsAgree(gpu, cpu, check);
    // On the host only the totals, in float64.
    const hosted = measured.flatMap(({ plan }) => plan).filter((node) => /^(js|wasm)\./.test(node.kernel) && node.dtype !== "float64");
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} (${node.dtype}) ${node.kernel}`).join(", ")}`);
    await gw.backend.removeResource(gpu);
    await gw.backend.removeResource(cpu);
});

add("losses with weights of classes and samples train on the GPU, and on it and the CPU, as on the CPU", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const hosted = await weightedTrainingAgrees(gpu, cpu, check);
    check(hosted.length === 0, `on the host: ${hosted.join(", ")}`);
    await gw.backend.removeResource(gpu);
    await gw.backend.removeResource(cpu);
});

add("dropout, normalization, an embedding and a concatenation train on the GPU as on the CPU", async () => {
    const random = new Random(12, "tokens");
    const samples = Array.from({ "length": 60 }, () => {
        const tokens = Array.from({ "length": 4 }, () => random.below(9));
        const numbers = Array.from({ "length": 3 }, () => random.normal());
        return { tokens, numbers, "label": (tokens[0] + tokens[1]) % 2 === 0 ? [1, 0] : [0, 1] };
    });
    const train = async (resource) => {
        const tokens = new gw.layers.Input({ "shape": [4], "dtype": "int32" });
        const numbers = new gw.layers.Input({ "shape": [3] });
        const embedded = new gw.layers.Flatten().connect(new gw.layers.Embedding({ "inputDim": 8, "outputDim": 3, "embeddingsInitializer": new gw.initializers.RandomUniform({ "seed": 1 }) }).connect(tokens));
        const joined = new gw.layers.Concatenate().connect(embedded, numbers);
        const hidden = new gw.layers.Dense({ "units": 12, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(joined);
        const normal = new gw.layers.BatchNormalization().connect(hidden);
        const dropped = new gw.layers.Dropout({ "rate": 0.3 }).connect(normal);
        const scores = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(new gw.layers.LayerNormalization().connect(dropped));
        const model = await gw.model.create({
            "inputs": [tokens, numbers],
            "outputs": [scores],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({
            "x": [new Tensor(sample.tokens, [4], { "dtype": "int32" }), new Tensor(sample.numbers, [3])],
            "y": new Tensor(sample.label, [2])
        }), { "batch": 12 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 4 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    // The same values are dropped on both: otherwise the losses would differ far more.
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `loss of epoch ${index}`);
    });
    const kernels = new Set(trained.model.plan().nodes.map((node) => node.kernel));
    for (const name of [`${gpuBackend.name}.randomUniform.philox`, `${gpuBackend.name}.gather.rows`, `${gpuBackend.name}.scatterAdd.direct`, `${gpuBackend.name}.concat.copy`, `${gpuBackend.name}.slice.copy`]) {
        check(kernels.has(name), `${name} runs on the GPU`);
    }
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

// Sequences through TimeDistributed, the activation layers, the normalizations, dropout of whole
// channels and noise, then merged with a second input; the random draws are the same on both.
add("the reshaping, merging, activation, normalization and noise layers train on the GPU as on the CPU", async () => {
    const random = new Random(14, "sequences");
    const samples = Array.from({ "length": 48 }, () => {
        const steps = Array.from({ "length": 12 }, () => random.normal());
        const extra = Array.from({ "length": 4 }, () => random.normal());
        return { steps, extra, "label": steps[0] + steps[5] + extra[0] > 0 ? [1, 0] : [0, 1] };
    });
    const train = async (resource) => {
        const L = gw.layers;
        const he = (seed) => new gw.initializers.HeNormal({ seed });
        const steps = new L.Input({ "shape": [3, 4] });
        const extra = new L.Input({ "shape": [4] });
        let x = new L.TimeDistributed({ "layer": new L.Dense({ "units": 6, "kernelInitializer": he(1) }) }).connect(steps);
        x = new L.SpatialDropout1D({ "rate": 0.25 }).connect(new L.PReLU({ "sharedAxes": [1] }).connect(x));
        x = new L.GaussianNoise({ "stddev": 0.1 }).connect(new L.GroupNormalization({ "groups": 3 }).connect(x));
        x = new L.Reshape({ "targetShape": [-1] }).connect(new L.Permute({ "dims": [2, 1] }).connect(x));
        x = new L.RMSNormalization().connect(new L.ReLU({ "negativeSlope": 0.1, "threshold": 0.1 }).connect(new L.Dense({ "units": 4, "kernelInitializer": he(2) }).connect(x)));
        const other = new L.ELU().connect(new L.Dense({ "units": 4, "kernelInitializer": he(3) }).connect(extra));
        const merged = new L.Concatenate().connect(
            new L.Subtract().connect(x, other), new L.Multiply().connect(x, other), new L.Average().connect(x, other),
            new L.Maximum().connect(x, other), new L.Minimum().connect(x, other), new L.Dot({ "axes": 1, "normalize": true }).connect(x, other)
        );
        let y = new L.UnitNormalization().connect(new L.GaussianDropout({ "rate": 0.2 }).connect(new L.LeakyReLU().connect(merged)));
        y = new L.AlphaDropout({ "rate": 0.1 }).connect(new L.Dense({ "units": 6, "activation": "selu", "kernelInitializer": he(4) }).connect(y));
        const scores = new L.Dense({ "units": 2, "kernelInitializer": he(5) }).connect(new L.Flatten().connect(new L.RepeatVector({ "n": 2 }).connect(y)));
        const model = await gw.model.create({
            "inputs": [steps, extra],
            "outputs": [new L.Activation({ "activation": "linear" }).connect(scores)],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({ "x": [new Tensor(sample.steps, [3, 4]), new Tensor(sample.extra, [4])], "y": new Tensor(sample.label, [2]) }), { "batch": 12 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 3 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-3, `loss of epoch ${index}`);
    });
    // The layers run on the GPU (the loss, the optimizer and the model's batch size, outside any
    // layer, keep small values in float64, on the host).
    const own = (node) => node.layer !== "" && node.layer !== "optimizer" && !/^(loss|metric):/.test(node.layer);
    const hosted = trained.model.plan().nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel));
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

// The layers of PyTorch's parameters, a class token and layer scales, on residual branches
// through stochastic depth of both modes: the GPU drops the samples (and the batches) the CPU drops.
add("layer scale, a class token and stochastic depth train on the GPU as on the CPU", async () => {
    const random = new Random(16, "residual");
    const samples = Array.from({ "length": 48 }, () => {
        const steps = Array.from({ "length": 12 }, () => random.normal());
        return { steps, "label": steps[0] + steps[7] > 0 ? [1, 0] : [0, 1] };
    });
    const names = ["token", "scale", "depth", "scale2", "depth2"];
    const train = async (resource) => {
        const L = gw.layers;
        const he = (seed) => new gw.initializers.HeNormal({ seed });
        const steps = new L.Input({ "shape": [3, 4] });
        const token = new L.ClassToken({ "initializer": new gw.initializers.RandomNormal({ "stddev": 0.5, "seed": 1 }), "name": "token" });
        const x = token.connect(new L.Dense({ "units": 6, "kernelInitializer": he(2) }).connect(steps));
        const branch = new L.LayerScale({ "initialValue": 0.5, "name": "scale" }).connect(new L.Dense({ "units": 6, "activation": "relu", "kernelInitializer": he(3) }).connect(x));
        const y = new L.Add().connect(x, new L.StochasticDepth({ "rate": 0.4, "seed": 2, "name": "depth" }).connect(branch));
        const second = new L.LayerScale({ "initialValue": 0.25, "name": "scale2" }).connect(new L.Dense({ "units": 6, "kernelInitializer": he(4) }).connect(y));
        const z = new L.Add().connect(y, new L.StochasticDepth({ "rate": 0.3, "mode": "batch", "name": "depth2" }).connect(second));
        const scores = new L.Dense({ "units": 2, "kernelInitializer": he(5) }).connect(new L.Flatten().connect(z));
        const model = await gw.model.create({
            "inputs": [steps],
            "outputs": [scores],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({ "x": new Tensor(sample.steps, [3, 4]), "y": new Tensor(sample.label, [2]) }), { "batch": 12 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 3 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    // The same samples are dropped on both: otherwise the losses would differ far more.
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `loss of epoch ${index}`);
    });
    const nodes = trained.model.plan().nodes;
    check(nodes.some((node) => node.layer === "depth" && node.kernel === `${gpuBackend.name}.randomUniform.philox`), "the samples' draws run on the GPU");
    // The batch's one draw ("batch") is a small value, which the placement keeps on the host
    // beside the step's count; the rest of the layers runs on the GPU.
    const batchDraw = (node) => node.layer === "depth2" && (node.op === "randomUniform" || node.op === "fused(greater)");
    const hosted = nodes.filter((node) => names.includes(node.layer) && /^(js|wasm)\./.test(node.kernel) && !batchDraw(node));
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

// The recurrent layers, both ways and with a padding mask: a Bidirectional LSTM, GRUs of both
// kinds (one reading backwards) and a SimpleRNN, over sequences padded with zeros in front.
add("the recurrent layers train on the GPU as on the CPU", async () => {
    const random = new Random(15, "recurrent");
    const samples = Array.from({ "length": 48 }, () => {
        const padding = random.below(5);
        const steps = Array.from({ "length": 6 }, (_, step) => (step < padding ? 0 : random.normal()));
        return { steps, "label": steps.reduce((sum, value) => sum + value, 0) > 0 ? [1, 0] : [0, 1] };
    });
    const train = async (resource) => {
        const L = gw.layers;
        const input = new L.Input({ "shape": [6] });
        const mask = new L.PaddingMask().connect(input);
        let x = new L.Reshape({ "targetShape": [6, 1] }).connect(input);
        x = new L.Bidirectional({ "layer": new L.LSTM({ "units": 4, "returnSequences": true, "mask": true }) }).connect(x, mask);
        x = new L.SimpleRNN({ "units": 3, "returnSequences": true }).connect(new L.GRU({ "units": 4, "returnSequences": true, "goBackwards": true }).connect(x));
        const last = new L.GRU({ "units": 3, "resetAfter": false, "mask": true }).connect(x, mask);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [new L.Dense({ "units": 2 }).connect(last)],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({ "x": new Tensor(sample.steps, [6]), "y": new Tensor(sample.label, [2]) }), { "batch": 12 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 3 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-3, `loss of epoch ${index}`);
    });
    const own = (node) => node.layer !== "" && node.layer !== "optimizer" && !/^(loss|metric):/.test(node.layer);
    const hosted = trained.model.plan().nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel));
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

// The convolution layers of one, two and three axes, on 36 numbers seen as a sequence of 12 steps
// of 3, as an image of 6 x 6 and as a clip of 4 frames of 3 x 3: causal, depthwise, separable,
// grouped, dilated and transposed.
add("the convolution layers of one, two and three axes train on the GPU as on the CPU", async () => {
    const random = new Random(16, "convolutions");
    const samples = Array.from({ "length": 48 }, () => {
        const x = Array.from({ "length": 36 }, () => random.normal());
        return { x, "label": x.reduce((sum, value) => sum + value, 0) > 0 ? [1, 0] : [0, 1] };
    });
    const train = async (resource) => {
        const L = gw.layers;
        const input = new L.Input({ "shape": [36] });
        let x = new L.Reshape({ "targetShape": [12, 3] }).connect(input);
        x = new L.Conv1D({ "filters": 4, "kernelSize": 3, "padding": "causal", "dilationRate": 2, "activation": "relu" }).connect(x);
        x = new L.DepthwiseConv1D({ "kernelSize": 3, "padding": "same", "depthMultiplier": 2 }).connect(x);
        x = new L.SeparableConv1D({ "filters": 4, "kernelSize": 3, "strides": 2, "padding": "same", "activation": "relu" }).connect(x);
        x = new L.Conv1DTranspose({ "filters": 2, "kernelSize": 3, "strides": 2, "padding": "same" }).connect(x);
        let y = new L.Reshape({ "targetShape": [6, 6, 1] }).connect(input);
        y = new L.DepthwiseConv2D({ "kernelSize": 3, "strides": 2, "padding": "same", "depthMultiplier": 4, "activation": "relu" }).connect(y);
        y = new L.SeparableConv2D({ "filters": 4, "kernelSize": 3, "padding": "same" }).connect(y);
        y = new L.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "groups": 2, "activation": "relu" }).connect(y);
        y = new L.Conv2DTranspose({ "filters": 2, "kernelSize": 3, "strides": 2, "padding": "same", "outputPadding": 1 }).connect(y);
        let z = new L.Reshape({ "targetShape": [4, 3, 3, 1] }).connect(input);
        z = new L.Conv3D({ "filters": 4, "kernelSize": [3, 2, 2], "strides": [2, 1, 1], "padding": "same", "activation": "relu" }).connect(z);
        z = new L.Conv3D({ "filters": 4, "kernelSize": 2, "padding": "same", "dilationRate": [2, 1, 1], "groups": 2 }).connect(z);
        z = new L.Conv3DTranspose({ "filters": 2, "kernelSize": [3, 2, 2], "strides": [2, 1, 1], "padding": "same" }).connect(z);
        const joined = new L.Concatenate().connect(new L.Flatten().connect(x), new L.Flatten().connect(y), new L.Flatten().connect(z));
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [new L.Dense({ "units": 2 }).connect(joined)],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({ "x": new Tensor(sample.x, [36]), "y": new Tensor(sample.label, [2]) }), { "batch": 12 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 3 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-3, `loss of epoch ${index}`);
    });
    const own = (node) => node.layer !== "" && node.layer !== "optimizer" && !/^(loss|metric):/.test(node.layer);
    const hosted = trained.model.plan().nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel));
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

// The pooling layers of one, two and three axes, on 36 numbers seen as a sequence of 12 steps of
// 3, as an image of 6 x 6 and as a clip of 4 frames of 3 x 3: windows that overlap, leave a rest
// or reach into the padding, and the global ones.
add("the pooling layers of one, two and three axes train on the GPU as on the CPU", async () => {
    const random = new Random(18, "pooling");
    const samples = Array.from({ "length": 48 }, () => {
        const x = Array.from({ "length": 36 }, () => random.normal());
        return { x, "label": x.reduce((sum, value) => sum + value, 0) > 0 ? [1, 0] : [0, 1] };
    });
    const train = async (resource) => {
        const L = gw.layers;
        const input = new L.Input({ "shape": [36] });
        let x = new L.Reshape({ "targetShape": [12, 3] }).connect(input);
        x = new L.Conv1D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(x);
        x = new L.MaxPooling1D({ "poolSize": 3, "strides": 2, "padding": "same" }).connect(x);
        x = new L.AveragePooling1D({ "poolSize": 2, "strides": 1, "padding": "same" }).connect(x);
        x = new L.GlobalMaxPooling1D().connect(x);
        let y = new L.Reshape({ "targetShape": [6, 6, 1] }).connect(input);
        y = new L.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(y);
        y = new L.MaxPooling2D({ "poolSize": 3, "strides": [2, 1], "padding": "same" }).connect(y);
        y = new L.AveragePooling2D({ "poolSize": [2, 3], "strides": [1, 2] }).connect(y);
        y = new L.GlobalAveragePooling2D().connect(y);
        let z = new L.Reshape({ "targetShape": [4, 3, 3, 1] }).connect(input);
        z = new L.Conv3D({ "filters": 2, "kernelSize": 2, "padding": "same", "activation": "relu" }).connect(z);
        z = new L.MaxPooling3D({ "poolSize": 2, "strides": 1, "padding": "same" }).connect(z);
        z = new L.AveragePooling3D({ "poolSize": [2, 3, 3], "strides": 2, "padding": "same" }).connect(z);
        z = new L.GlobalMaxPooling3D().connect(z);
        const joined = new L.Concatenate().connect(x, y, z);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [new L.Dense({ "units": 2 }).connect(joined)],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({ "x": new Tensor(sample.x, [36]), "y": new Tensor(sample.label, [2]) }), { "batch": 12 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 3 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-3, `loss of epoch ${index}`);
    });
    const own = (node) => node.layer !== "" && node.layer !== "optimizer" && !/^(loss|metric):/.test(node.layer);
    const hosted = trained.model.plan().nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel));
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

// The attention variants, with a padding mask (zeros in front), the causal mask and dropout:
// Attention scored both ways, AdditiveAttention, and GroupQueryAttention with two query heads for
// each key and value head.
add("Attention, AdditiveAttention and GroupQueryAttention train on the GPU as on the CPU", async () => {
    const random = new Random(17, "attention variants");
    const samples = Array.from({ "length": 48 }, () => {
        const padding = random.below(4);
        const steps = Array.from({ "length": 6 }, (_, step) => (step < padding ? 0 : random.normal()));
        return { steps, "label": steps.reduce((sum, value) => sum + value, 0) > 0 ? [1, 0] : [0, 1] };
    });
    const train = async (resource) => {
        const L = gw.layers;
        const input = new L.Input({ "shape": [6] });
        const mask = new L.PaddingMask().connect(input);
        const x = new L.Dense({ "units": 4 }).connect(new L.Reshape({ "targetShape": [6, 1] }).connect(input));
        const parts = [
            new L.Attention({ "useScale": true, "causal": true }).connect(x),
            new L.Attention({ "scoreMode": "concat", "mask": true }).connect(x, x, x, mask),
            new L.AdditiveAttention({ "mask": true, "dropout": 0.2 }).connect(x, x, mask),
            new L.GroupQueryAttention({ "headDim": 2, "queryHeads": 4, "keyValueHeads": 2, "causal": true, "mask": true }).connect(x, mask)
        ];
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [new L.Dense({ "units": 2 }).connect(new L.Flatten().connect(new L.Concatenate().connect(...parts)))],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (sample) => ({ "x": new Tensor(sample.steps, [6]), "y": new Tensor(sample.label, [2]) }), { "batch": 12 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 3 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-3, `loss of epoch ${index}`);
    });
    const own = (node) => node.layer !== "" && node.layer !== "optimizer" && !/^(loss|metric):/.test(node.layer);
    const hosted = trained.model.plan().nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel));
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

// A small Transformer, its attention causal and with dropout, trains on the GPU as on the CPU.
// With `mask`, its attention takes a PaddingMask of the tokens too, which are padded with 0 in
// front: steps that may look at no position (padding, and every step of a sequence of padding
// alone) included. Without dropout, its attention is one op, also in training.
const smallTransformer = (mask, dropout = 0.2) => async () => {
    const random = new Random(13, "sequences");
    const samples = Array.from({ "length": 48 }, () => {
        const padding = mask ? 6 - random.below(7) : 0;
        return Array.from({ "length": 6 }, (_, step) => (step < padding ? 0 : (mask ? 1 + random.below(4) : random.below(5))));
    });
    const train = async (resource) => {
        const seeded = (seed) => new gw.initializers.GlorotUniform({ seed });
        const tokens = new gw.layers.Input({ "shape": [6], "dtype": "int32" });
        const embedded = new gw.layers.PositionEmbedding().connect(new gw.layers.Embedding({ "inputDim": 5, "outputDim": 8 }).connect(tokens));
        const sources = mask ? [embedded, new gw.layers.PaddingMask().connect(tokens)] : [embedded];
        const attended = new gw.layers.MultiHeadAttention({ "heads": 2, "keyDim": 4, "causal": true, mask, dropout, "kernelInitializer": seeded(1) }).connect(...sources);
        const block = new gw.layers.LayerNormalization().connect(new gw.layers.Add().connect(embedded, attended));
        const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": seeded(2) }).connect(block);
        const scores = new gw.layers.Dense({ "units": 5, "kernelInitializer": seeded(3) }).connect(new gw.layers.Add().connect(block, new gw.layers.Dense({ "units": 8 }).connect(hidden)));
        const model = await gw.model.create({
            "inputs": [tokens],
            "outputs": [scores],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        // Token t is to be predicted from token t - 2 (class 0 where that is padding).
        const dataset = new gw.data.Dataset(async (sequence) => ({
            "x": new Tensor(sequence, [6], { "dtype": "int32" }),
            "y": new Tensor(Array.from({ "length": 30 }, (_, index) => (index % 5 === (Math.floor(index / 5) < 2 ? 0 : sequence[Math.floor(index / 5) - 2]) ? 1 : 0)), [6, 5])
        }), { "batch": 16 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 4 });
        return { model, history };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await train(cpu);
    const trained = await train(gpu);
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `loss of epoch ${index}`);
    });
    // Its Dense projections run on the GPU as one kernel each, and attention and its gradient as
    // kernels of their own, with dropout (which they draw themselves) and without.
    const nodes = trained.model.plan().nodes;
    const kernels = nodes.map((node) => node.kernel);
    const expected = dropout > 0
        ? [`${gpuBackend.name}.dense.`, `${gpuBackend.name}.attentionDropout.`, `${gpuBackend.name}.attentionDropoutGrad.`]
        : [`${gpuBackend.name}.dense.`, `${gpuBackend.name}.attention.`, `${gpuBackend.name}.attentionGrad.`];
    for (const prefix of expected) {
        check(kernels.some((kernel) => kernel.startsWith(prefix)), `${prefix}* runs on the GPU: ${[...new Set(kernels)].join(", ")}`);
    }
    // So does the padding mask's "or" (maximum); its "and" with the causal mask is the attention
    // op's own.
    if (mask) {
        const generated = nodes.filter((node) => node.kernel === `${gpuBackend.name}.generated`).map((node) => node.op);
        check(generated.some((group) => group.includes("maximum")), `maximum runs on the GPU: ${generated.join(", ")}`);
    }
    await reference.model.dispose();
    await trained.model.dispose();
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
};

add("a small Transformer trains on the GPU as on the CPU", smallTransformer(false));
add("a small Transformer with a padding mask trains on the GPU as on the CPU", smallTransformer(true));
add("a small Transformer without dropout trains on the GPU as on the CPU, its attention one op", smallTransformer(false, 0));
add("a small Transformer with a padding mask and without dropout trains on the GPU as on the CPU", smallTransformer(true, 0));

// The README model with fixed seeds and made-up data, trained on a resource (with Adam, or
// `optimizer`).
async function trainReadme(resource, { epochs = 3, onBatchEnd, optimizer = new gw.optimizers.Adam({ "learningRate": 0.001 }) } = {}) {
    const input = new gw.layers.Flatten({ "shape": [128] });
    const dense = new gw.layers.Dense({ "units": 128, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 7 }) });
    const output = new gw.layers.Dense({ "units": 10, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 8 }) });
    dense.connect(input);
    output.connect(dense);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "metrics": [new gw.metrics.PSNR()],
        optimizer,
        "resources": [resource]
    });
    const random = new Random(1, "data");
    const samples = Array.from({ "length": 100 }, () => {
        const x = Array.from({ "length": 128 }, () => random.uniform());
        return { x, "y": Array.from({ "length": 10 }, (_, j) => x.slice(j * 12, j * 12 + 12).reduce((sum, value) => sum + value, 0) / 12) };
    });
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new Tensor(x, [128]), "y": new Tensor(y, [10]) }), { "batch": 32 });
    dataset.add(...samples);
    const callback = onBatchEnd && ((batch) => onBatchEnd(batch, model, dataset));
    const history = await model.fit(dataset, { epochs, "callbacks": { "onBatchEnd": callback } });
    const evaluation = await model.evaluate(dataset);
    const probe = new Tensor(samples.slice(0, 3).flatMap((sample) => sample.x), [3, 128]);
    const predicted = await model.predict(probe);
    const prediction = Array.from(await predicted.data());
    predicted.dispose();
    probe.dispose();
    return { model, history, evaluation, prediction };
}

add("the optimizers train the README model on the GPU as on the CPU, updating its weights there", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        for (const make of [
            () => new gw.optimizers.SGD({ "learningRate": 0.05, "momentum": 0.9, "nesterov": true, "weightDecay": 0.01 }),
            () => new gw.optimizers.RMSprop({ "momentum": 0.5, "centered": true, "clipValue": 0.1 }),
            () => new gw.optimizers.Adagrad({ "learningRate": 0.05 }),
            () => new gw.optimizers.Adadelta({ "learningRate": 0.5 }),
            () => new gw.optimizers.Adamax({ "learningRate": 0.01 }),
            () => new gw.optimizers.Nadam({ "learningRate": 0.005 }),
            () => new gw.optimizers.Lion({ "learningRate": 0.001, "weightDecay": 0.1 })
        ]) {
            const name = make().constructor.typeName;
            const reference = await trainReadme(cpu, { "optimizer": make() });
            const gpuDevice = getResource(gpu).device;
            let submits = 0;
            gpuDevice.submit = function submit() {
                submits++;
                return Object.getPrototypeOf(this).submit.call(this);
            };
            const batches = [];
            const trained = await trainReadme(gpu, { "optimizer": make(), "onBatchEnd": () => batches.push(submits) });
            delete gpuDevice.submit;
            // Each step waits for the GPU once, at its end, for the loss: what the host keeps
            // (the count of updates, Nadam's product of momenta) adds no wait.
            batches.forEach((count, index) => check(count === index + 1, `${name}: submits after batch ${index}: ${count}`));
            trained.history.forEach((epoch, index) => {
                agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `${name}: loss of epoch ${index}`);
            });
            agree(trained.prediction, reference.prediction, "float32", 1e-4, `${name}: predictions`);
            // The weights' updates run on the GPU; the host calculates only the step's float64
            // scalars (the learning rate, the decay's share of it, the coefficients of the count
            // of updates and Nadam's product of momenta), each group of them ending in its cast
            // to float32 for the GPU.
            const updates = trained.model.plan().nodes.filter((node) => node.layer === "optimizer");
            const scalar = (node) => node.dtype === "float64" || node.op.replace(/^fused\((.*)\)$/, "$1").split(", ").at(-1) === "cast";
            const hosted = updates.filter((node) => /^(js|wasm)\./.test(node.kernel) && !scalar(node));
            check(updates.some((node) => node.kernel.startsWith(`${gpuBackend.name}.`)) && hosted.length === 0, `${name}, on the host: ${hosted.map((node) => `${node.op} (${node.dtype})`).join(", ")}`);
            await reference.model.dispose();
            await trained.model.dispose();
        }
    } finally {
        await gw.backend.removeResource(cpu);
        await gw.backend.removeResource(gpu);
    }
});

add("the regression losses train a model on the GPU as on the CPU, their work there", async () => {
    const random = new Random(3, "regression data");
    // Positive targets away from 0, which every regression loss takes.
    const samples = Array.from({ "length": 48 }, () => {
        const x = Array.from({ "length": 16 }, () => random.uniform());
        return { x, "y": [x[0] + x[1] + 0.5, 2 * x[2] + 0.5, 3 * x[3] + 1] };
    });
    const train = async (resource, loss) => {
        const input = new gw.layers.Input({ "shape": [16] });
        const hidden = new gw.layers.Dense({ "units": 24, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 5 }) }).connect(input);
        const output = new gw.layers.Dense({ "units": 3, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 6 }) }).connect(hidden);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [loss], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), "resources": [resource] });
        const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new Tensor(x, [16]), "y": new Tensor(y, [3]) }), { "batch": 16 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 3 });
        const probe = new Tensor(samples.slice(0, 4).flatMap((sample) => sample.x), [4, 16]);
        const predicted = await model.predict(probe);
        const prediction = Array.from(await predicted.data());
        predicted.dispose();
        probe.dispose();
        return { model, history, prediction };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        for (const make of [
            () => new gw.losses.MeanAbsoluteError(), () => new gw.losses.Huber({ "delta": 0.5 }), () => new gw.losses.LogCosh(),
            () => new gw.losses.MeanSquaredLogarithmicError(), () => new gw.losses.MeanAbsolutePercentageError(), () => new gw.losses.CosineSimilarity(),
            () => new gw.losses.Poisson()
        ]) {
            const name = make().constructor.typeName;
            const reference = await train(cpu, make());
            const trained = await train(gpu, make());
            trained.history.forEach((epoch, index) => {
                agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `${name}: loss of epoch ${index}`);
            });
            agree(trained.prediction, reference.prediction, "float32", 1e-4, `${name}: predictions`);
            // Each value's loss and its mean per sample run on the GPU; the host adds up the
            // samples' losses in float64, as it does for every loss.
            const hosted = trained.model.plan().nodes.filter((node) => node.layer.startsWith("loss:") && /^(js|wasm)\./.test(node.kernel) && node.dtype !== "float64");
            check(hosted.length === 0, `${name}, on the host: ${hosted.map((node) => `${node.op} (${node.dtype})`).join(", ")}`);
            await reference.model.dispose();
            await trained.model.dispose();
        }
    } finally {
        await gw.backend.removeResource(cpu);
        await gw.backend.removeResource(gpu);
    }
});

add("the classification and segmentation losses train a model on the GPU as on the CPU, their work there", async () => {
    const train = async (resource, loss, samples, activation) => {
        const input = new gw.layers.Input({ "shape": [16] });
        const hidden = new gw.layers.Dense({ "units": 24, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 5 }) }).connect(input);
        const output = new gw.layers.Dense({ "units": 3, activation, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 6 }) }).connect(hidden);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [loss], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), "resources": [resource] });
        const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new Tensor(x, [16]), "y": classTarget(y) }), { "batch": 16 });
        dataset.add(...samples);
        const history = await model.fit(dataset, { "epochs": 3 });
        const probe = new Tensor(samples.slice(0, 4).flatMap((sample) => sample.x), [4, 16]);
        const predicted = await model.predict(probe);
        const prediction = Array.from(await predicted.data());
        predicted.dispose();
        probe.dispose();
        return { model, history, prediction };
    };
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        for (const [make, numbers = false, activation] of CLASSIFICATION_LOSSES) {
            const random = new Random(4, "classification data");
            const samples = classSamples(48, () => random.uniform(), numbers);
            const name = make().constructor.typeName;
            const reference = await train(cpu, make(), samples, activation);
            const trained = await train(gpu, make(), samples, activation);
            trained.history.forEach((epoch, index) => {
                agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-4, `${name}: loss of epoch ${index}`);
            });
            agree(trained.prediction, reference.prediction, "float32", 1e-4, `${name}: predictions`);
            // Each loss runs on the GPU, but for the host's sum of the samples' losses in float64.
            const hosted = trained.model.plan().nodes.filter((node) => node.layer.startsWith("loss:") && /^(js|wasm)\./.test(node.kernel) && node.dtype !== "float64");
            check(hosted.length === 0, `${name}, on the host: ${hosted.map((node) => `${node.op} (${node.dtype})`).join(", ")}`);
            await reference.model.dispose();
            await trained.model.dispose();
        }
    } finally {
        await gw.backend.removeResource(cpu);
        await gw.backend.removeResource(gpu);
    }
});

add("the README model trains on the GPU as on the CPU, waiting for the GPU once per step", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const reference = await trainReadme(cpu);

    // Count how often a step sends work and waits for it.
    const gpuDevice = getResource(gpu).device;
    let submits = 0;
    gpuDevice.submit = function submit() {
        submits++;
        return Object.getPrototypeOf(this).submit.call(this);
    };
    const batches = [];
    const trained = await trainReadme(gpu, { "onBatchEnd": () => batches.push(submits) });
    delete gpuDevice.submit;

    // Each training step waits once: at its end, for the loss. The metrics are on the host.
    batches.forEach((count, index) => check(count === index + 1, `submits after batch ${index}: ${count}`));
    trained.history.forEach((epoch, index) => {
        agree(epoch.losses.train, reference.history[index].losses.train, "float64", 1e-5, `loss of epoch ${index}`);
        agree(epoch.metrics.train, reference.history[index].metrics.train, "float64", 1e-5, `PSNR of epoch ${index}`);
    });
    agree(trained.evaluation.losses, reference.evaluation.losses, "float64", 1e-5, "evaluated loss");
    agree(trained.evaluation.metrics, reference.evaluation.metrics, "float64", 1e-5, "evaluated PSNR");
    agree(trained.prediction, reference.prediction, "float32", 1e-4, "prediction");
    check(gw.memory().bytes[gpu] > 0, "the model holds GPU memory");
    // The layers' products, and those of their gradients, which read transposes as they are (of
    // few rows, at this batch size, on the kernel of few rows).
    const products = trained.model.plan().nodes.map((node) => node.kernel);
    const onGpu = (op) => products.some((name) => name.startsWith(`${gpuBackend.name}.${op}.`));
    check(onGpu("dense") && onGpu("matmulTransposed"), `products on the GPU: ${products.join(", ")}`);

    await reference.model.dispose();
    await trained.model.dispose();
    // Everything the model had on the GPU is freed.
    check(gw.memory().bytes[gpu] === undefined, "GPU memory after dispose");
    await gw.backend.removeResource(cpu);
    await gw.backend.removeResource(gpu);
});

add("calls during training on the GPU change nothing: steps take turns on the device", async () => {
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const plainRun = await trainReadme(gpu);
    // An evaluation that is not awaited goes on while training does, and a prediction runs
    // between two steps. Neither trains, so training must come out exactly the same.
    const pending = [];
    const busy = await trainReadme(gpu, {
        "onBatchEnd": async (batch, model, dataset) => {
            pending.push(model.evaluate(dataset));
            const probe = new Tensor(new Float32Array(2 * 128).fill(0.5), [2, 128]);
            (await model.predict(probe)).dispose();
            probe.dispose();
        }
    });
    const evaluations = await Promise.all(pending);
    check(evaluations.length === 12, `${evaluations.length} evaluations`);
    check(evaluations.every((evaluation) => Number.isFinite(evaluation.losses[0]) && Number.isFinite(evaluation.metrics[0])), "finite evaluations");
    same(busy.history, plainRun.history, "history");
    same(busy.prediction, plainRun.prediction, "prediction");
    await plainRun.model.dispose();
    await busy.model.dispose();
    check(gw.memory().bytes[gpu] === undefined, "GPU memory after dispose");
    await gw.backend.removeResource(gpu);
});

// A Dense layer whose weights are of another dtype, calculated in it.
class NarrowDense extends gw.layers.Layer {
    constructor(options) {
        super(options);
        this.dtype = options.dtype;
    }

    build([shape]) {
        this.weights = this.addVariable("weights", [shape.at(-1), 4], { "dtype": this.dtype, "initializer": new gw.initializers.HeNormal({ "seed": 5 }) });
    }

    call([x], ops) {
        return ops.cast(ops.matmul(ops.cast(x, this.dtype), ops.read(this.weights)), "float32");
    }
}

// Trains a small model with a NarrowDense layer on "js" and on "webgpu"; returns both losses,
// both evaluations with the declared and with the master weights, and the GPU model's plan.
async function trainNarrow(dtype) {
    const losses = [];
    const evaluations = [];
    let plan = null;
    for (const backend of ["js", gpuBackend.name]) {
        const resource = await gw.backend.addResource({ backend });
        const input = new gw.layers.Input({ "shape": [6] });
        const hidden = new gw.layers.Dense({ "units": 8, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 6 }) }).connect(input);
        const narrow = new NarrowDense({ "name": "narrow", dtype }).connect(hidden);
        const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 9 }) }).connect(narrow);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [output],
            "losses": [new gw.losses.MeanSquaredError()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            "resources": [resource]
        });
        const dataset = new gw.data.Dataset(async (index) => ({
            "x": new Tensor(Array.from({ "length": 6 }, (_, j) => Math.sin(index + j)), [6]),
            "y": new Tensor([Math.cos(index), index % 2], [2])
        }), { "batch": 8 });
        dataset.add(...Array.from({ "length": 24 }, (_, index) => index));
        const history = await model.fit(dataset, { "epochs": 3 });
        losses.push(history.map((epoch) => epoch.losses.train[0]));
        evaluations.push({
            "declared": (await model.evaluate(dataset)).losses[0],
            "master": (await model.evaluate(dataset, { "weights": "master" })).losses[0]
        });
        if (backend === gpuBackend.name) {
            plan = model.plan();
        }
        await model.dispose();
        await gw.backend.removeResource(resource);
    }
    return { "cpu": losses[0], "gpu": losses[1], "evaluations": { "cpu": evaluations[0], "gpu": evaluations[1] }, plan };
}

add("a float16 layer trains on the GPU, widened", async () => {
    const { cpu, gpu, plan } = await trainNarrow("float16");
    // The tiled kernel, or on a device with matrix units their kernel (vulkan/kernels/matrix-product.js),
    // which may finish the product with the work after it (finished-products.js; float16's only).
    const product = (node) => (node.op === "matmul" && node.dtype === "float16") || node.op.startsWith("fused(matmul,");
    check(plan.nodes.some((node) => product(node) && node.kernel?.startsWith(`${gpuBackend.name}.matmul.`)), "float16 matmul on the GPU");
    // A float32 difference on the GPU can move a float16 value by a step.
    agree(gpu, cpu, "float64", 1e-2, "losses");
});

add("an fp8 layer trains on the GPU with float32 master weights, which evaluate() can measure", async () => {
    const { cpu, gpu, evaluations, plan } = await trainNarrow("fp8_e4m3");
    // The optimizer updates the float32 master on the GPU; the forward pass rounds it to fp8.
    check(plan.nodes.some((node) => node.op === "matmul" && node.dtype === "fp8_e4m3" && node.kernel === `${gpuBackend.name}.matmul.tiled`), "fp8 matmul on the GPU");
    check(!plan.nodes.some((node) => node.layer === "optimizer" && node.dtype === "fp8_e4m3"), "the optimizer works in float32");
    // A float32 difference on the GPU can move a master across an fp8 tie, so the losses agree
    // within a few percent; the masters themselves are float32 and agree closely.
    agree(gpu, cpu, "float64", 5e-2, "losses");
    agree([evaluations.gpu.declared], [evaluations.cpu.declared], "float64", 5e-2, "declared weights");
    agree([evaluations.gpu.master], [evaluations.cpu.master], "float64", 5e-2, "master weights");
    check(evaluations.gpu.master !== evaluations.gpu.declared, "the masters are not the fp8 weights");
});

add("int8 and int4 scaled weights train on the GPU as on the CPU, and their file loads on either", async () => {
    // A model with a precision plan of int8 and int4 kernels, trained on "js" and on "webgpu"
    // from the same values.
    const runs = [];
    const cpu = await gw.backend.addResource({ "backend": "js" });
    for (const backend of ["js", gpuBackend.name]) {
        const resource = backend === "js" ? cpu : await gw.backend.addResource({ backend });
        const input = new gw.layers.Input({ "shape": [8] });
        const hidden = new gw.layers.Dense({ "name": "hidden", "units": 8, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 6 }) }).connect(input);
        const output = new gw.layers.Dense({ "name": "output", "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 9 }) }).connect(hidden);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "resources": [resource] });
        const scaled = await gw.precision.apply(model, { "weights": { "hidden/kernel": "int8", "output/kernel": "int4" } }, { "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
        const dataset = arrayDataset(waveSamples(24), { "batch": 8 });
        const history = await scaled.fit(dataset, { "epochs": 3 });
        const probe = new Tensor(waveSamples(3).flatMap(({ x }) => x), [3, 8]);
        const predicted = await scaled.predict(probe);
        runs.push({
            "losses": history.map((epoch) => epoch.losses.train[0]),
            "master": (await scaled.evaluate(dataset, { "weights": "master" })).losses[0],
            "predictions": Array.from(await predicted.data()),
            "file": await exportBytes(scaled),
            "plan": scaled.plan(),
            probe
        });
        predicted.dispose();
        await model.dispose();
        await scaled.dispose();
        if (resource !== cpu) {
            await gw.backend.removeResource(resource);
        }
    }
    const [onCpu, onGpu] = runs;
    // The rounding, a reduction and element-wise ops, runs on the GPU.
    const host = onGpu.plan.nodes.filter((node) => (node.layer === "hidden" || node.layer === "output") && !node.kernel.startsWith(`${gpuBackend.name}.`));
    check(host.length === 0, `on the host: ${host.map((node) => `${node.op} ${node.kernel}`).join(", ")}`);
    // A float32 difference on the GPU can move a master across a halfway point between two
    // codes, so the losses agree within a few percent; the masters are float32.
    agree(onGpu.losses, onCpu.losses, "float64", 5e-2, "losses");
    agree([onGpu.master], [onCpu.master], "float64", 5e-2, "master weights");
    // The GPU's file holds its codes: on the CPU, it predicts what the model on the GPU did,
    // within the GPU's sums and divisions (a code next to a halfway point could differ by one).
    const loaded = await gw.model.import(onGpu.file, { "resources": [cpu] });
    const fromFile = await loaded.predict(onGpu.probe);
    agree(Array.from(await fromFile.data()), onGpu.predictions, "float32", 1e-3, "the GPU's file on the CPU");
    fromFile.dispose();
    runs.forEach(({ probe }) => probe.dispose());
    await loaded.dispose();
    await gw.backend.removeResource(cpu);
});

// True if the GPU that the cases run on holds float64 ("vulkan" on most GPUs; "webgpu" never).
async function gpuHoldsFloat64() {
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        return getResource(gpu).device.canStore("float64");
    } finally {
        await gw.backend.removeResource(gpu);
    }
}

add("a float64 layer trains as on the CPU: on the host, or on a GPU that holds float64 on it", async () => {
    const holds = await gpuHoldsFloat64();
    const { cpu, gpu, plan } = await trainNarrow("float64");
    const runs = holds ? `${gpuBackend.name}.` : "js.";
    check(plan.nodes.some((node) => node.op === "matmul" && node.dtype === "float64" && node.kernel.startsWith(runs)), `float64 matmul on ${holds ? "the GPU" : "the host"}`);
    agree(gpu, cpu, "float64", 1e-4, "losses");
});

add("diagnostics tell which dtypes run widened on the GPU, and what runs on the host", async ({ device }) => {
    const holds = await gpuHoldsFloat64();
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const modelWith = async (dtype) => {
        const input = new gw.layers.Input({ "shape": [6] });
        let last = new gw.layers.Dense({ "units": 8, "name": "hidden" }).connect(input);
        if (dtype) {
            last = new NarrowDense({ "name": "narrow", dtype }).connect(last);
        }
        return gw.model.create({
            "inputs": [input],
            "outputs": [new gw.layers.Dense({ "units": 2 }).connect(last)],
            "losses": [new gw.losses.MeanSquaredError({ "name": "mse" })],
            "metrics": [new gw.metrics.PSNR({ "name": "psnr" })],
            "optimizer": new gw.optimizers.Adam(),
            "resources": [gpu]
        });
    };
    const summary = (model) => model.diagnostics().map(({ level, code, dtype, computeDType, storageDType }) => [level, code, dtype, computeDType, storageDType].filter(Boolean).join(" "));

    // The built-in loss, metric and optimizer keep small sums in float64, on the host: an info, on
    // a GPU without float64.
    const plain = await modelWith(null);
    same(summary(plain), holds ? [] : ["info dtype-on-host float64"], "plain model");
    if (!holds) {
        same(plain.diagnostics()[0].layers, ["loss:mse", "metric:psnr", "optimizer"], "where the float64 comes from");
    }
    await plain.dispose();

    // fp8 runs on the GPU, calculated in float32 and stored in 16 bits where it can be.
    const fp8 = await modelWith("fp8_e4m3");
    const stored = device.storageDType("fp8_e4m3");
    same(summary(fp8), [`warning dtype-widened fp8_e4m3 float32 ${stored}`, ...(holds ? [] : ["info dtype-on-host float64"]), "info master-weights fp8_e4m3"], "fp8 model");
    check(fp8.diagnostics()[0].message.includes("The results are fp8_e4m3's; the speed is float32's."), fp8.diagnostics()[0].message);
    await fp8.dispose();

    // A float64 layer of the user's own runs on the host, on a GPU without float64: a warning.
    const wide = await modelWith("float64");
    same(summary(wide), holds ? [] : ["warning dtype-on-host float64"], "float64 model");
    if (!holds) {
        check(wide.diagnostics()[0].layers.includes("narrow"), "the layer is named");
    }
    await wide.dispose();
    await gw.backend.removeResource(gpu);

    // A sum of saturating integers could wrap on the GPU, so it runs on the host.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 8], "int4");
    const executable = new Executable(graph, { "fetches": [ops.reduceSum(x, [1]), ops.add(x, x)] }, { "backend": gpuBackend.name, device, "resource": "test-gpu" });
    const notes = summarize(executable.notes, "test-gpu");
    executable.dispose();
    // The sum is calculated in float64 on the host, the doubling in int32 on the GPU. (Nodes of a
    // bare graph come from no layer, so moving them is only an info.)
    same(notes.map(({ level, code, dtype, computeDType, ops: noted }) => [level, code, dtype, computeDType ?? null, noted]), [
        ["warning", "dtype-widened", "int4", "float64", ["reduceSum"]],
        ["warning", "dtype-widened", "int4", "int32", ["add"]],
        ["info", "op-on-host", "int4", null, ["reduceSum"]]
    ], "int4 sum");
});

add("a model trained on the GPU saves, resumes exactly from a checkpoint, and loads on the CPU", async () => {
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const input = new gw.layers.Input({ "shape": [6] });
    const hidden = new gw.layers.Dense({ "units": 8, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 6 }) }).connect(input);
    const narrow = new NarrowDense({ "name": "narrow", "dtype": "fp8_e4m3" }).connect(hidden);
    const whole = await gw.model.create({
        "inputs": [input],
        "outputs": [narrow],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
        "resources": [gpu]
    });
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new Tensor(Array.from({ "length": 6 }, (_, j) => Math.sin(index + j)), [6]),
        "y": new Tensor([Math.cos(index), Math.sin(index), index % 2, 0.5], [4])
    }), { "batch": 8, "shuffle": true, "seed": 3 });
    dataset.add(...Array.from({ "length": 24 }, (_, index) => index));
    let checkpoint = null;
    const history = await whole.fit(dataset, {
        "epochs": 4,
        "callbacks": {
            "onEpochEnd": async (epoch) => {
                if (epoch === 1) {
                    // Read back from the GPU: weights, fp8 masters and Adam's state.
                    checkpoint = await exportBytes(whole, { "optimizer": true });
                }
            }
        }
    });
    const resumed = await gw.model.import(checkpoint, { "resources": [gpu] });
    same(await resumed.fit(dataset, { "epochs": 2 }), history.slice(2), "the epochs after the checkpoint");

    const probe = new Tensor(Array.from({ "length": 12 }, (_, index) => Math.cos(index)), [2, 6]);
    const predict = async (model) => {
        const output = await model.predict(probe);
        const values = Array.from(await output.data());
        output.dispose();
        return values;
    };
    const final = await exportBytes(whole);
    const onCpu = await gw.model.import(final, { "resources": [cpu] });
    // The same fp8 weights; the GPU's float32 sums can move a result across an fp8 tie.
    agree(await predict(onCpu), await predict(whole), "float32", 0.15, "predictions on the CPU");
    // Quantized, read back from the GPU: the same codes on either side.
    const quantized = await exportBytes(whole, { "quantize": "int8" });
    const quantizedOnGpu = await gw.model.import(quantized, { "resources": [gpu] });
    const quantizedOnCpu = await gw.model.import(quantized, { "resources": [cpu] });
    agree(await predict(quantizedOnGpu), await predict(quantizedOnCpu), "float32", 0.15, "quantized predictions");
    probe.dispose();
    for (const model of [whole, resumed, onCpu, quantizedOnGpu, quantizedOnCpu]) {
        await model.dispose();
    }
    await gw.backend.removeResource(gpu);
    await gw.backend.removeResource(cpu);
});

add("on the GPU the next batch loads while a step runs, and a pass that ends early frees it", async () => {
    const before = gw.memory();
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const random = new Random(41, "ahead");
    const samples = Array.from({ "length": 40 }, () => Array.from({ "length": 8 }, () => random.uniform()));
    // A model, and a dataset of 5 batches of 8 whose loader counts its calls and fails for the
    // sample `failing`.
    const setup = async (resource, failing = -1) => {
        const input = new gw.layers.Input({ "shape": [8] });
        const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam(), "resources": [resource] });
        const counter = { "loaded": 0 };
        const dataset = new gw.data.Dataset(async (index) => {
            counter.loaded++;
            if (index === failing) {
                throw new Error("no such sample");
            }
            return { "x": new Tensor(samples[index], [8]), "y": new Tensor([0, 1], [2]) };
        }, { "batch": 8 });
        dataset.add(...samples.map((_, index) => index));
        return { model, dataset, counter };
    };
    try {
        // When batch i ends, the GPU has had loading of batch i + 1 started; "js", whose steps run
        // on the thread that loads, loads it when it is due.
        for (const [resource, early] of [[gpu, true], [cpu, false]]) {
            const { model, dataset, counter } = await setup(resource);
            const extra = [];
            await model.fit(dataset, { "epochs": 1, "callbacks": { "onBatchEnd": (batch) => extra.push(counter.loaded - (batch + 1) * 8) } });
            const expected = early ? extra.slice(0, -1).every((count) => count > 0) && extra.at(-1) === 0 : extra.every((count) => count === 0);
            check(expected, `${resource}: samples loaded beyond the batches that ended: ${extra.join(", ")}`);
            await model.dispose();
        }
        // A loader that fails while a step runs: fit() fails with its error when its batch is due.
        {
            const { model, dataset } = await setup(gpu, 20);
            let ended = 0;
            await rejects(model.fit(dataset, { "epochs": 1, "callbacks": { "onBatchEnd": () => ended++ } }), (error) => error.message.includes("no such sample"), "fit with a failing loader");
            check(ended === 2, `${ended} batches ended before the one that failed`);
            await model.dispose();
        }
        // A fit stopped from a callback, and one whose resource goes: the batch loaded ahead is freed.
        {
            const { model, dataset } = await setup(gpu);
            await model.fit(dataset, { "epochs": 1, "callbacks": { "onBatchEnd": () => model.dispose() } });
        }
        {
            const doomed = await gw.backend.addResource({ "backend": gpuBackend.name });
            const { model, dataset } = await setup(doomed);
            await rejects(model.fit(dataset, { "epochs": 1, "callbacks": { "onBatchEnd": () => gw.backend.removeResource(doomed) } }),
                (error) => error instanceof gw.errors.ResourceLostError, "fit on a removed resource");
            await model.dispose();
        }
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
    const after = gw.memory();
    check(after.tensors === before.tensors && after.bytes.host === before.bytes.host, `${after.tensors - before.tensors} tensors left behind`);
});

add("without a callback after every batch, steps follow each other on the GPU, with the same results", async () => {
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    // Counts the steps in flight: sent to the device, their results not read back yet.
    const device = getResource(gpu).device;
    const submit = device.submit.bind(device);
    let inFlight = 0;
    let most = 0;
    // A submit's end is held back until the next submit, or for 50 ms: whether steps overlap is
    // then the pass's doing alone. (On a loaded machine the device had finished a step before the
    // thread sent the next one, and the count was 1.)
    let submits = 0;
    const held = [];
    device.submit = async () => {
        const number = ++submits;
        held.splice(0).forEach((release) => release());
        inFlight++;
        most = Math.max(most, inFlight);
        try {
            const result = await submit();
            if (submits === number) {
                await new Promise((resolve) => {
                    held.push(resolve);
                    setTimeout(resolve, 50);
                });
            }
            return result;
        } finally {
            inFlight--;
        }
    };
    const random = new Random(42, "overlap");
    const samples = Array.from({ "length": 64 }, () => Array.from({ "length": 16 }, () => random.uniform()));
    // A model trained on the first `batches` batches of `samples`; batch `bad` has data that does
    // not fit the model. Resolves to { history, error, inFlight, predicted }.
    const train = async ({ callbacks = {}, narrow = null, batches = 8, epochs = 2, bad = -1 } = {}) => {
        const input = new gw.layers.Input({ "shape": [16] });
        let last = new gw.layers.Dense({ "units": 32, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        if (narrow) {
            last = new NarrowDense({ "name": "narrow", "dtype": narrow }).connect(last);
        }
        const output = new gw.layers.Dense({ "units": 4, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(last);
        // A metric sums each batch into a float64 variable on the host, after the step's turn.
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "metrics": [new gw.metrics.MeanAbsoluteError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), "resources": [gpu] });
        const dataset = new gw.data.Dataset(async (index) => ({
            "x": new Tensor(Math.floor(index / 8) === bad ? [...samples[index], 0] : samples[index], [Math.floor(index / 8) === bad ? 17 : 16]),
            "y": new Tensor(samples[index].slice(0, 4), [4])
        }), { "batch": 8 });
        dataset.add(...samples.slice(0, batches * 8).map((_, index) => index));
        most = 0;
        let history = null;
        let error = null;
        try {
            history = await model.fit(dataset, { epochs, callbacks });
        } catch (failure) {
            error = failure;
        }
        const steps = most;
        const probe = new Tensor(samples.slice(0, 4).flat(), [4, 16]);
        const predicted = await model.predict(probe);
        const values = Array.from(await predicted.data());
        predicted.dispose();
        probe.dispose();
        await model.dispose();
        return { history, error, "inFlight": steps, "predicted": values };
    };
    try {
        // Two steps in flight without a callback, one with: the same losses, metrics and weights.
        const following = await train();
        const waiting = await train({ "callbacks": { "onBatchEnd": () => {} } });
        check(following.inFlight === 2 && waiting.inFlight === 1, `steps in flight: ${following.inFlight} and ${waiting.inFlight}`);
        same(following.history, waiting.history, "losses");
        same(following.predicted, waiting.predicted, "predictions");
        // A step that sends work to the device twice (a float64 layer between two of the GPU, on a
        // GPU without float64) keeps its turn until its results are read back.
        const holds = await gpuHoldsFloat64();
        const twice = await train({ "narrow": "float64" });
        check(twice.inFlight === (holds ? 2 : 1), `steps in flight with a float64 layer: ${twice.inFlight}`);
        // A batch whose data does not fit stops fit() there, before a later batch trains: the
        // weights are those of the batches before it.
        const stopped = await train({ "bad": 3 });
        check(stopped.error?.message.includes("Model input"), `the fit's error: ${stopped.error?.message}`);
        same(stopped.predicted, (await train({ "batches": 3, "epochs": 1 })).predicted, "predictions after the batches before the bad one");
    } finally {
        await gw.backend.removeResource(gpu);
    }
});

// A long run: a model trained round after round of batch sizes (more than an executable keeps the
// plans of: core/runtime/executable/prepared-plans.js), evaluated and predicting after each epoch.
// On "vulkan" and "cuda" its values are 3 to 33 MiB (a hidden layer of 262,144 units), so that the
// larger have blocks of their own and the rest share them; "webgpu" makes a buffer of each value,
// and a narrow layer serves (SwiftShader, in software, took minutes for the wide one). What the GPU
// holds after an epoch is counted where its memory is made and freed (blocks, staging memory, the
// frees that wait for work: helpers/held-memory.js). Once the blocks have settled, in the first two
// rounds, it is what it held after the same epoch of the round before, and never more than in those
// (step 6 of the hardening plan).
add("a model trained round after round of batch sizes, evaluated and predicting after each epoch, holds the same memory of the GPU in each round", async () => {
    const counter = await countedMemory(gpuBackend.name);
    const { tensors } = gw.memory();
    let gpu = null;
    let model = null;
    const probe = new Tensor(waveSamples(4).flatMap(({ x }) => x), [4, 8]);
    const rounds = [];
    try {
        gpu = await gw.backend.addResource({ "backend": gpuBackend.name, ...counter.options });
        const input = new gw.layers.Input({ "shape": [8] });
        const units = gpuBackend.name === "webgpu" ? 4096 : 262144;
        const hidden = new gw.layers.Dense({ units, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const output = new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(new gw.layers.LayerNormalization().connect(hidden));
        model = await gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), "resources": [gpu] });
        const samples = waveSamples(48);
        for (let round = 0; round < 4; round++) {
            const held = [];
            for (const batch of [8, 16, 5, 32, 3, 12]) {
                await model.fit(arrayDataset(samples, { batch }), { "epochs": 1 });
                await model.evaluate(arrayDataset(samples, { "batch": batch + 1 }));
                const predicted = await model.predict(probe);
                await predicted.data();
                predicted.dispose();
                held.push(counter.held());
            }
            rounds.push(held);
        }
    } finally {
        probe.dispose();
        await model?.dispose();
        if (gpu !== null) {
            await gw.backend.removeResource(gpu);
        }
        counter.restore();
    }
    same(rounds[3], rounds[2], `the bytes held after each epoch of the fourth round and of the third (the first two: ${rounds[0]}; ${rounds[1]})`);
    check(Math.max(...rounds[3]) <= Math.max(...rounds[0], ...rounds[1]), `the most held in the fourth round, ${Math.max(...rounds[3])} bytes, is no more than in the first two`);
    check(gw.memory().tensors === tensors, `${gw.memory().tensors - tensors} tensor(s) left behind`);
});

add("removing the GPU resource during fit() stops it with ResourceLostError", async () => {
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    let removed = false;
    await rejects(trainReadme(gpu, {
        "onBatchEnd": async () => {
            if (!removed) {
                removed = true;
                await gw.backend.removeResource(gpu);
            }
        }
    }), (error) => error instanceof gw.errors.ResourceLostError && error.resource === gpu, "fit");
    check(gw.memory().bytes[gpu] === undefined, "GPU memory after removal");
});

add("a GPU that another instance offers trains, evaluates, predicts and saves as the GPU itself", async () => {
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    // The other instance is this one, over a MessageChannel, which Node and browsers both have.
    const { port1, port2 } = new MessageChannel();
    gw.backend.offerResources(gw.backend.createChannel(port2), { "resources": [gpu] });
    const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": gw.backend.createChannel(port1), "resource": gpu } });
    const samples = waveSamples(32);
    const trainOn = async (resource) => {
        const input = new gw.layers.Input({ "name": "features", "shape": [8] });
        const hidden = new gw.layers.Dense({ "name": "hidden", "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const output = new gw.layers.Dense({ "name": "scores", "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input], "outputs": [output], "resources": [resource],
            "losses": [new gw.losses.MeanSquaredError({ "name": "error" })], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
        });
        const logs = await model.fit(arrayDataset(samples, { "batch": 8 }), { "epochs": 2 });
        const evaluation = await model.evaluate(arrayDataset(samples, { "batch": 8 }));
        const probe = new gw.data.Tensor(samples.slice(0, 3).flatMap((sample) => sample.x), [3, 8]);
        const predicted = await model.predict(probe);
        // Values on the GPU, read back through the other instance.
        const predictions = Array.from(await predicted.data());
        const saved = Array.from(await exportBytes(model, { "optimizer": true }));
        [probe, predicted].forEach((tensor) => tensor.dispose());
        await model.dispose();
        return { "losses": logs.map((log) => log.losses.train), evaluation, predictions, saved };
    };
    try {
        same(await trainOn(remote), await trainOn(gpu), "on the offered GPU");
    } finally {
        await gw.backend.removeResource(remote);
        await gw.backend.removeResource(gpu);
        port1.close();
        port2.close();
    }
});

add("a precision plan applied on the GPU: narrow weights and layer outputs, as on the CPU", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const samples = waveSamples(32);
    const input = new gw.layers.Input({ "shape": [8] });
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
    const output = new gw.layers.Dense({ "name": "scores", "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "resources": [cpu],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    try {
        await model.fit(arrayDataset(samples, { "batch": 8 }), { "epochs": 2 });
        const plan = { "weights": { "hidden/kernel": "fp8_e4m3", "scores/kernel": "float16" }, "activations": { "hidden": "bfloat16" } };
        const resultsOn = async (resource) => {
            const applied = await gw.precision.apply(model, plan, { "resources": [resource] });
            const probe = new gw.data.Tensor(samples.flatMap((sample) => sample.x), [32, 8]);
            const predicted = await applied.predict(probe);
            const predictions = Array.from(await predicted.data());
            const { losses } = await applied.evaluate(arrayDataset(samples, { "batch": 8 }));
            const weights = gw.precision.planOf(applied).weights;
            [probe, predicted].forEach((tensor) => tensor.dispose());
            await applied.dispose();
            return { predictions, losses, weights };
        };
        const [here, there] = [await resultsOn(cpu), await resultsOn(gpu)];
        same(there.weights, here.weights, "the plan's weights");
        // The GPU rounds exactly as the host; its sums differ within float32 precision, which can
        // move a bfloat16 output by a step.
        agree(there.predictions, here.predictions, "float32", 2e-2, "predictions");
        agree(there.losses, here.losses, "float32", 2e-2, "loss");
    } finally {
        await model.dispose();
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
});

add("weights read from the GPU and set back, from the host or from the GPU, change no result", async () => {
    const resource = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        for (const [plan, place] of [[false, null], [true, null], [false, resource]]) {
            const { equal, moved } = await weightsSetBack({ plan, "resources": [resource] }, place);
            equal.forEach(([what, before, after]) => check(before.length === after.length && before.every((value, index) => Object.is(value, after[index])), `${what}: ${after}, not ${before}`));
            moved.forEach(([what, before, between]) => check(before.some((value, index) => value !== between[index]), `${what}: training moves it`));
        }
    } finally {
        await gw.backend.removeResource(resource);
    }
});

add("early stopping on the GPU ends with the best epoch's weights, bit for bit", async () => {
    const resource = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        for (const plan of [false, true]) {
            const { epochs, equal, moved } = await bestWeightsRestored({ plan, "resources": [resource] });
            check(epochs === 5, `stopped after ${epochs} epochs, not 5`);
            equal.forEach(([what, best, after]) => check(best.length === after.length && best.every((value, index) => Object.is(value, after[index])), `${what}: ${after}, not ${best}`));
            moved.forEach(([what, last, after]) => check(last.some((value, index) => value !== after[index]), `${what}: training moved it`));
        }
    } finally {
        await gw.backend.removeResource(resource);
    }
});

add("gradients accumulated over batches train on the GPU as on the CPU, and as one large batch", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        await accumulatedTrainingAgrees(cpu, gpu, check);
    } finally {
        await Promise.all([cpu, gpu].map((id) => gw.backend.removeResource(id)));
    }
});

add("weights with regularizers train on the GPU as on the CPU, the terms there", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        await regularizedTrainingAgrees(cpu, gpu);
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
});

add("a model generates on the GPU: its decoding pass gives predict()'s scores, and those the CPU's", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        await generationAgrees(cpu, gpu);
    } finally {
        await Promise.all([cpu, gpu].map((id) => gw.backend.removeResource(id)));
    }
});

add("a model with rotary positions and an output layer tied to its embedding trains on the GPU as on the CPU", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        await rotaryTrainingAgrees(cpu, gpu);
    } finally {
        await Promise.all([cpu, gpu].map((id) => gw.backend.removeResource(id)));
    }
});

// predict() calls on one GPU ran one at a time, each waiting for its results before the next was
// sent. Calls made without waiting for each other now run beside each other: the device's turns
// keep their order, and a prediction's turn ends at its submit, so that the next is sent while its
// results come back (decision 3 of the inference-speed plan). Results are those of calls made one
// by one; a fit() between them still waits for the calls before it, and those after it see its
// weights.
add("predictions made without waiting for each other overlap on one GPU, with the results of calls made one by one", async () => {
    const random = new Random(41, "overlap");
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    const input = new gw.layers.Input({ "shape": [6] });
    const hidden = new gw.layers.Dense({ "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 4 }) }).connect(input);
    const scores = new gw.layers.Dense({ "units": 3, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 5 }) }).connect(hidden);
    const model = await gw.model.create({ "inputs": [input], "outputs": [scores], "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }), "resources": [gpu] });
    // Batch sizes that change from call to call, so that the calls use several plans.
    const inputs = [1, 3, 1, 5, 2, 1, 3, 8].map((batch) => new Tensor(Array.from({ "length": batch * 6 }, () => random.normal()), [batch, 6]));
    const valuesOf = async (call) => {
        const result = await call;
        const values = Array.from(await result.data());
        result.dispose();
        return values;
    };
    const sameBits = (a, b) => a.length === b.length && a.every((value, index) => Object.is(value, b[index]));
    try {
        check(model.distribution().mode === "single", "one resource");
        const oneByOne = [];
        for (const x of inputs) {
            oneByOne.push(await valuesOf(model.predict(x)));
        }
        const together = await Promise.all(inputs.map((x) => valuesOf(model.predict(x))));
        together.forEach((values, index) => check(sameBits(values, oneByOne[index]), `call ${index} made beside the others`));
        // A fit() between predictions: those before it see the old weights, those after the new.
        const dataset = new gw.data.Dataset(async (k) => ({ "x": new Tensor(Array.from({ "length": 6 }, (_, j) => Math.sin(k + j)), [6]), "y": new Tensor([k % 3 === 0 ? 1 : 0, k % 3 === 1 ? 1 : 0, k % 3 === 2 ? 1 : 0], [3]) }), { "batch": 4 });
        dataset.add(...Array.from({ "length": 16 }, (_, k) => k));
        const before = valuesOf(model.predict(inputs[1]));
        const fitted = model.fit(dataset, { "epochs": 1 });
        const after = valuesOf(model.predict(inputs[1]));
        const [old, , updated] = await Promise.all([before, fitted, after]);
        check(sameBits(old, oneByOne[1]), "a prediction made before fit() has the old weights");
        check(!sameBits(updated, old), "a prediction made after fit() has the new weights");
        check(sameBits(updated, await valuesOf(model.predict(inputs[1]))), "and the same as one made once fit() has ended");
    } finally {
        inputs.forEach((x) => x.dispose());
        await model.dispose();
        await gw.backend.removeResource(gpu);
    }
});

add("an imported ONNX model (a residual block as PyTorch exports one) predicts and trains on the GPU as on the CPU", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        await onnxTrainingAgrees(cpu, gpu);
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
});

// What models do since 2026-12-08, as the WebGL cases (cases/webgl/models.js) check it too.
const onBoth = (check) => async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ "backend": gpuBackend.name });
    try {
        await check(cpu, gpu);
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
};

add("a generator and a critic in phases (the generator on every second batch, samples weighed, with metrics) train on the GPU as on the CPU", onBoth(phasesAgree));
add("the running averages of a model's weights are kept on the GPU as on the CPU, and predict() and evaluate() read them", onBoth(averagesAgree));
add("a BatchNormalization on two paths trains on the GPU as on the CPU, its averages updated once per path", onBoth(sharedNormAgrees));
add("weights in PyTorch's layout load into a model on the GPU as on the CPU, which then predicts and trains as there", onBoth(pytorchImportAgrees));

// 16-bit models end to end, where every pass of a device's step joins (fusion, finished products,
// reductions through the work before them, statistics), with a last batch smaller than the others
// (helpers/mixed-precision-models.js).
add("a residual network trains in float32, bfloat16 and float16 on the GPU as on the CPU, its convolutions on the matrix units where the device has them", onBoth((cpu, gpu) => mixedTrainingAgrees(cpu, gpu, "residual")));
add("a small Transformer with a tied output layer trains in float32, bfloat16 and float16 on the GPU as on the CPU, its products and attention on the matrix units where the device has them", onBoth((cpu, gpu) => mixedTrainingAgrees(cpu, gpu, "transformer")));
add("a small Transformer with dropout in its attention trains in float32, bfloat16 and float16 on the GPU as on the CPU", onBoth((cpu, gpu) => mixedTrainingAgrees(cpu, gpu, "transformer", { "attentionDropout": 0.1 })));
