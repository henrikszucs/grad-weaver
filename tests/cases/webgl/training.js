// WebGL cases: models that train on "webgl2" and "webgl" as on the CPU, within float32 precision
// (the README model, a model with each optimizer and with each regression loss, a convolutional
// network with dropout and normalization, whose random numbers and integer work run on the host,
// sequences through TimeDistributed, the normalizations and noise, the recurrent layers, the
// attention variants, a model of tokens and the convolution layers of one, two and three axes);
// the metrics of classes; losses with weights; regularizers; weights read and set back; what
// "auto" takes; and removing the resource.

import gw from "../../../src/index.js";
import { probeContext } from "../../../src/backend/webgl/context.js";
import { webgl, webgl2 } from "../../../src/backend/webgl/index.js";
import { Random } from "../../../src/core/random.js";
import { agree, caseList, check } from "../webgpu/checks.js";
import { accumulatedTrainingAgrees } from "../../helpers/accumulated-models.js";
import { generationAgrees } from "../../helpers/generation-models.js";
import { classMetricsAgree } from "../../helpers/metric-models.js";
import { classSamples, classTarget, CLASSIFICATION_LOSSES } from "../../helpers/models.js";
import { onnxTrainingAgrees } from "../../helpers/onnx-models.js";
import { regularizedTrainingAgrees } from "../../helpers/regularized-models.js";
import { bestWeightsRestored } from "../../helpers/watched-models.js";
import { weightsSetBack } from "../../helpers/weight-models.js";
import { weightedTrainingAgrees } from "../../helpers/weighted-models.js";

export const { cases, add } = caseList();

const MODULES = { "webgl2": webgl2, "webgl": webgl };

// Trains a model made by `layers()` on `resource` and returns its losses, an evaluation and the
// model's predictions for the first samples. `between()` runs before each call on the model and
// after each batch, as an application's drawing would; `target(y)` makes a sample's target.
export async function trainOn(resource, layers, samples, {
    shape, loss, epochs, batch, between = () => {}, optimizer = () => new gw.optimizers.Adam({ "learningRate": 0.01 }), target = (y) => new gw.data.Tensor(y, [y.length]), metrics = () => []
}) {
    const { input, output } = layers();
    between();
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "resources": [resource],
        "losses": [loss()], "metrics": metrics(), "optimizer": optimizer()
    });
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, shape), "y": target(y) }), { batch });
    dataset.add(...samples);
    between();
    const history = await model.fit(dataset, { epochs, "callbacks": { "onBatchEnd": () => between() } });
    between();
    const evaluation = await model.evaluate(dataset);
    const probe = new gw.data.Tensor(samples.slice(0, 3).flatMap((sample) => sample.x), [3, ...shape]);
    between();
    const predicted = await model.predict(probe);
    const predictions = Array.from(await predicted.data());
    [probe, predicted].forEach((tensor) => tensor.dispose());
    const plan = model.plan();
    await model.dispose();
    return { "losses": history.map((epoch) => epoch.losses.train[0]), "evaluation": evaluation.losses[0], predictions, plan };
}

// Runs `use({ cpu, gpu })` with a resource of the CPU and one of the backend, removed afterwards.
// A case that trains many models trains them all on one pair: each resource of the backend has a
// WebGL context of its own, and WebKit loses a page's oldest context (the resource that later
// cases share) once it has too many, counting those of removed resources.
async function withResources(backend, use) {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ backend });
    try {
        return await use({ cpu, gpu });
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
}

// Trains on the CPU and on the backend, on the resources `on` ({ cpu, gpu }) or on new ones, and
// checks that they agree. Resolves to the plan of the backend's model.
async function trainsAsOnTheCpu(backend, layers, samples, options, tolerance, on = null) {
    if (on === null) {
        return withResources(backend, (resources) => trainsAsOnTheCpu(backend, layers, samples, options, tolerance, resources));
    }
    const reference = await trainOn(on.cpu, layers, samples, options);
    const trained = await trainOn(on.gpu, layers, samples, options);
    agree(trained.losses, reference.losses, "float64", tolerance, "losses");
    agree([trained.evaluation], [reference.evaluation], "float64", tolerance, "evaluation");
    agree(trained.predictions, reference.predictions, "float32", tolerance, "predictions");
    return trained.plan;
}

add("the README model trains as on the CPU, its products and updates on the GPU", async ({ backend }) => {
    const random = new Random(1, "readme data");
    const samples = Array.from({ "length": 100 }, () => {
        const x = Array.from({ "length": 128 }, () => random.uniform());
        return { x, "y": Array.from({ "length": 10 }, (_, j) => x.slice(j * 12, j * 12 + 12).reduce((sum, value) => sum + value, 0) / 12) };
    });
    const layers = () => {
        const input = new gw.layers.Input({ "shape": [128] });
        const dense = new gw.layers.Dense({ "units": 128, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 7 }) }).connect(input);
        return { input, "output": new gw.layers.Dense({ "units": 10, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 8 }) }).connect(dense) };
    };
    const plan = await trainsAsOnTheCpu(backend, layers, samples, { "shape": [128], "loss": () => new gw.losses.MeanSquaredError(), "epochs": 3, "batch": 32 }, 1e-4);
    // The weights' gradients read their transposes as they are (matmulTransposed).
    const products = plan.nodes.filter((node) => /^(matmul|matmulTransposed)$/.test(node.op));
    check(products.length > 0 && products.every((node) => node.kernel.startsWith(`${backend}.${node.op}.`)), `the products run on the GPU: ${products.map((node) => node.kernel).join(", ")}`);
});

add("the optimizers train as on the CPU, updating the weights on the GPU", async ({ backend }) => {
    const random = new Random(2, "optimizer data");
    const samples = Array.from({ "length": 48 }, () => {
        const x = Array.from({ "length": 16 }, () => random.uniform());
        return { x, "y": [x.slice(0, 8).reduce((sum, value) => sum + value, 0) / 8, x[15] - x[0]] };
    });
    const layers = () => {
        const input = new gw.layers.Input({ "shape": [16] });
        const hidden = new gw.layers.Dense({ "units": 24, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(input);
        return { input, "output": new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 4 }) }).connect(hidden) };
    };
    await withResources(backend, async (on) => {
        for (const optimizer of [
            () => new gw.optimizers.SGD({ "learningRate": 0.05, "momentum": 0.9, "nesterov": true, "weightDecay": 0.01 }),
            () => new gw.optimizers.RMSprop({ "momentum": 0.5, "centered": true, "clipValue": 0.1 }),
            () => new gw.optimizers.Adagrad({ "learningRate": 0.05 }),
            () => new gw.optimizers.Adadelta({ "learningRate": 0.5 }),
            () => new gw.optimizers.Adamax({ "learningRate": 0.01 }),
            () => new gw.optimizers.Nadam({ "learningRate": 0.005 }),
            () => new gw.optimizers.Lion({ "learningRate": 0.001, "weightDecay": 0.1 })
        ]) {
            const plan = await trainsAsOnTheCpu(backend, layers, samples, { "shape": [16], "loss": () => new gw.losses.MeanSquaredError(), "epochs": 3, "batch": 16, optimizer }, 1e-4, on);
            // The host calculates only the step's float64 scalars (the learning rate, the decay's
            // share of it, the coefficients of the count of updates and Nadam's product of momenta),
            // each group of them ending in its cast to float32 for the GPU.
            const scalar = (node) => node.dtype === "float64" || node.op.replace(/^fused\((.*)\)$/, "$1").split(", ").at(-1) === "cast";
            const hosted = plan.nodes.filter((node) => node.layer === "optimizer" && /^(js|wasm)\./.test(node.kernel) && !scalar(node));
            check(hosted.length === 0, `${optimizer().constructor.typeName}, on the host: ${hosted.map((node) => `${node.op} (${node.dtype})`).join(", ")}`);
        }
    });
});

add("the regression losses train as on the CPU, their work on the GPU", async ({ backend }) => {
    const random = new Random(3, "regression data");
    // Positive targets away from 0, which every regression loss takes.
    const samples = Array.from({ "length": 48 }, () => {
        const x = Array.from({ "length": 16 }, () => random.uniform());
        return { x, "y": [x[0] + x[1] + 0.5, 2 * x[2] + 0.5, 3 * x[3] + 1] };
    });
    const layers = () => {
        const input = new gw.layers.Input({ "shape": [16] });
        const hidden = new gw.layers.Dense({ "units": 24, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 5 }) }).connect(input);
        return { input, "output": new gw.layers.Dense({ "units": 3, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 6 }) }).connect(hidden) };
    };
    await withResources(backend, async (on) => {
        for (const loss of [
            () => new gw.losses.MeanAbsoluteError(), () => new gw.losses.Huber({ "delta": 0.5 }), () => new gw.losses.LogCosh(),
            () => new gw.losses.MeanSquaredLogarithmicError(), () => new gw.losses.MeanAbsolutePercentageError(), () => new gw.losses.CosineSimilarity(),
            () => new gw.losses.Poisson()
        ]) {
            const plan = await trainsAsOnTheCpu(backend, layers, samples, { "shape": [16], loss, "epochs": 3, "batch": 16 }, 1e-4, on);
            // Each value's loss and its mean per sample run on the GPU; the host adds up the samples'
            // losses in float64, as it does for every loss.
            const hosted = plan.nodes.filter((node) => node.layer.startsWith("loss:") && /^(js|wasm)\./.test(node.kernel) && node.dtype !== "float64");
            check(hosted.length === 0, `${loss().constructor.typeName}, on the host: ${hosted.map((node) => `${node.op} (${node.dtype})`).join(", ")}`);
        }
    });
});

add("the classification and segmentation losses train as on the CPU, their work on the GPU", async ({ backend }) => {
    await withResources(backend, async (on) => {
        for (const [loss, numbers = false, activation] of CLASSIFICATION_LOSSES) {
            const random = new Random(4, "classification data");
            const samples = classSamples(48, () => random.uniform(), numbers);
            const layers = () => {
                const input = new gw.layers.Input({ "shape": [16] });
                const hidden = new gw.layers.Dense({ "units": 24, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 5 }) }).connect(input);
                return { input, "output": new gw.layers.Dense({ "units": 3, activation, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 6 }) }).connect(hidden) };
            };
            const plan = await trainsAsOnTheCpu(backend, layers, samples, { "shape": [16], loss, "epochs": 3, "batch": 16, "target": classTarget }, 1e-4, on);
            // Each loss runs on the GPU, but for the host's sum of the samples' losses in float64; on
            // "webgl" too, which holds class numbers as indices for their comparisons.
            const hosted = plan.nodes.filter((node) => node.layer.startsWith("loss:") && /^(js|wasm)\./.test(node.kernel) && node.dtype !== "float64");
            check(hosted.length === 0, `${loss().constructor.typeName}, on the host: ${hosted.map((node) => `${node.op} (${node.dtype})`).join(", ")}`);
        }
    });
});

add("a convolutional network with dropout and normalization trains as on the CPU", async ({ backend }) => {
    const random = new Random(13, "images");
    // Is the bright square in the top half or the bottom half of an 8 x 8 image?
    const samples = Array.from({ "length": 48 }, () => {
        const row = random.below(7);
        const column = random.below(7);
        const x = Array.from({ "length": 64 }, () => random.uniform() * 0.2);
        for (const [dy, dx] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
            x[(row + dy) * 8 + column + dx] = 1;
        }
        return { x, "y": row < 3 ? [1, 0] : [0, 1] };
    });
    const layers = () => {
        const input = new gw.layers.Input({ "shape": [8, 8, 1] });
        // No bias before batch normalization, which takes any shift away: its gradient would be
        // rounding noise, which Adam makes steps of, different on every backend.
        const first = new gw.layers.Conv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "activation": "relu", "useBias": false, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
        const pooled = new gw.layers.MaxPooling2D().connect(first);
        const normalized = new gw.layers.BatchNormalization().connect(pooled);
        const second = new gw.layers.Conv2D({ "filters": 6, "kernelSize": 3, "strides": 2, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(normalized);
        const dropped = new gw.layers.Dropout({ "rate": 0.25, "seed": 4 }).connect(second);
        const averaged = new gw.layers.GlobalAveragePooling2D().connect(dropped);
        return { input, "output": new gw.layers.Dense({ "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 3 }) }).connect(averaged) };
    };
    const plan = await trainsAsOnTheCpu(backend, layers, samples, { "shape": [8, 8, 1], "loss": () => new gw.losses.SoftmaxCrossEntropy(), "epochs": 3, "batch": 16 }, 1e-3);
    const kernels = new Set(plan.nodes.map((node) => node.kernel));
    for (const op of ["conv2d", "conv2dTranspose", "conv2dKernelGradient", "reduceMax"]) {
        check(kernels.has(`${backend}.${op}.direct`), `${op} runs on the GPU: ${[...kernels].join(", ")}`);
    }
});

add("sequences through TimeDistributed, the normalizations and noise train as on the CPU", async ({ backend }) => {
    const random = new Random(14, "sequences");
    const samples = Array.from({ "length": 48 }, () => {
        const x = Array.from({ "length": 12 }, () => random.normal());
        return { x, "y": x[0] + x[5] > 0 ? [1, 0] : [0, 1] };
    });
    const layers = () => {
        const L = gw.layers;
        const he = (seed) => new gw.initializers.HeNormal({ seed });
        const input = new L.Input({ "shape": [3, 4] });
        let x = new L.TimeDistributed({ "layer": new L.Dense({ "units": 6, "kernelInitializer": he(1) }) }).connect(input);
        x = new L.SpatialDropout1D({ "rate": 0.25 }).connect(new L.PReLU({ "sharedAxes": [1] }).connect(x));
        x = new L.GaussianNoise({ "stddev": 0.1 }).connect(new L.GroupNormalization({ "groups": 3 }).connect(x));
        x = new L.Reshape({ "targetShape": [-1] }).connect(new L.Permute({ "dims": [2, 1] }).connect(x));
        x = new L.RMSNormalization().connect(new L.ReLU({ "negativeSlope": 0.1, "threshold": 0.1 }).connect(new L.Dense({ "units": 4, "kernelInitializer": he(2) }).connect(x)));
        x = new L.Dot({ "axes": 1, "normalize": true }).connect(x, new L.Maximum().connect(x, new L.ELU().connect(x)));
        x = new L.AlphaDropout({ "rate": 0.1 }).connect(new L.GaussianDropout({ "rate": 0.2 }).connect(new L.Dense({ "units": 6, "activation": "selu", "kernelInitializer": he(3) }).connect(x)));
        return { input, "output": new L.Dense({ "units": 2, "kernelInitializer": he(4) }).connect(new L.UnitNormalization().connect(x)) };
    };
    const plan = await trainsAsOnTheCpu(backend, layers, samples, { "shape": [3, 4], "loss": () => new gw.losses.SoftmaxCrossEntropy(), "epochs": 3, "batch": 12 }, 1e-3);
    // Of the layers' work, only the random numbers are drawn on the host (the loss, the optimizer
    // and the model's batch size, outside any layer, keep small values in float64 there too).
    const own = (node) => node.layer !== "" && node.layer !== "optimizer" && !/^(loss|metric):/.test(node.layer);
    const hosted = plan.nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel) && node.op !== "randomUniform");
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
});

add("the recurrent layers, both ways and with a padding mask, train as on the CPU", async ({ backend }) => {
    const random = new Random(15, "recurrent");
    // Sequences of 6 numbers padded with zeros in front: is their sum above zero?
    const samples = Array.from({ "length": 48 }, () => {
        const padding = random.below(5);
        const x = Array.from({ "length": 6 }, (_, step) => (step < padding ? 0 : random.normal()));
        return { x, "y": x.reduce((sum, value) => sum + value, 0) > 0 ? [1, 0] : [0, 1] };
    });
    const layers = () => {
        const L = gw.layers;
        const input = new L.Input({ "shape": [6] });
        const mask = new L.PaddingMask().connect(input);
        let x = new L.Reshape({ "targetShape": [6, 1] }).connect(input);
        x = new L.Bidirectional({ "layer": new L.LSTM({ "units": 4, "returnSequences": true, "mask": true }) }).connect(x, mask);
        x = new L.SimpleRNN({ "units": 3, "returnSequences": true }).connect(new L.GRU({ "units": 4, "returnSequences": true, "goBackwards": true }).connect(x));
        return { input, "output": new L.Dense({ "units": 2 }).connect(new L.GRU({ "units": 3, "resetAfter": false, "mask": true }).connect(x, mask)) };
    };
    const plan = await trainsAsOnTheCpu(backend, layers, samples, { "shape": [6], "loss": () => new gw.losses.SoftmaxCrossEntropy(), "epochs": 3, "batch": 12 }, 1e-3);
    const own = (node) => node.layer !== "" && node.layer !== "optimizer" && !/^(loss|metric):/.test(node.layer);
    const hosted = plan.nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel));
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
});

add("Attention, AdditiveAttention and GroupQueryAttention, with masks and dropout, train as on the CPU", async ({ backend }) => {
    const random = new Random(17, "attention variants");
    // Sequences of 6 numbers padded with zeros in front: is their sum above zero?
    const samples = Array.from({ "length": 48 }, () => {
        const padding = random.below(4);
        const x = Array.from({ "length": 6 }, (_, step) => (step < padding ? 0 : random.normal()));
        return { x, "y": x.reduce((sum, value) => sum + value, 0) > 0 ? [1, 0] : [0, 1] };
    });
    const layers = () => {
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
        return { input, "output": new L.Dense({ "units": 2 }).connect(new L.Flatten().connect(new L.Concatenate().connect(...parts))) };
    };
    const plan = await trainsAsOnTheCpu(backend, layers, samples, { "shape": [6], "loss": () => new gw.losses.SoftmaxCrossEntropy(), "epochs": 3, "batch": 12 }, 1e-3);
    // Only the dropout's random numbers are drawn on the host.
    const own = (node) => node.layer !== "" && node.layer !== "optimizer" && !/^(loss|metric):/.test(node.layer);
    const hosted = plan.nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel) && node.op !== "randomUniform");
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
});

add("a model of tokens (Embedding, PaddingMask, a sparse loss and its accuracy) trains as on the CPU, its comparisons and gathers on the GPU", async ({ backend }) => {
    const random = new Random(18, "tokens");
    // Sequences of 6 tokens from 1 to 7 padded with zeros in front: which of 1, 2 and 3 comes most often?
    const samples = Array.from({ "length": 48 }, () => {
        const padding = random.below(3);
        const x = Array.from({ "length": 6 }, (_, step) => (step < padding ? 0 : 1 + random.below(7)));
        const counts = [1, 2, 3].map((token) => x.filter((each) => each === token).length);
        return { x, "y": [counts.indexOf(Math.max(...counts))] };
    });
    const layers = () => {
        const L = gw.layers;
        const input = new L.Input({ "shape": [6] });
        const mask = new L.PaddingMask().connect(input);
        const x = new L.Embedding({ "inputDim": 8, "outputDim": 4 }).connect(input);
        const attended = new L.Attention({ "mask": true }).connect(x, x, x, mask);
        return { input, "output": new L.Dense({ "units": 3 }).connect(new L.Flatten().connect(attended)) };
    };
    const plan = await trainsAsOnTheCpu(backend, layers, samples, {
        "shape": [6], "epochs": 3, "batch": 12, "target": classTarget,
        "loss": () => new gw.losses.SparseSoftmaxCrossEntropy({ "ignoreClass": 2 }),
        "metrics": () => [new gw.metrics.SparseCategoricalAccuracy({ "ignoreClass": 2 })]
    }, 1e-4);
    // On the host, of the layers, the loss and the metric, only sums in float64 and int32 results:
    // the tokens cast to int32 for the Embedding, and the metric's count of the positions that count.
    const own = (node) => node.layer !== "" && node.layer !== "optimizer";
    const hosted = plan.nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel) && node.dtype !== "float64" && node.dtype !== "int32");
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} (${node.dtype}) ${node.kernel}`).join(", ")}`);
});

add("the metrics of classes count what they count on the CPU", async ({ backend }) => {
    await withResources(backend, async ({ cpu, gpu }) => {
        const measured = await classMetricsAgree(gpu, cpu, check);
        // On the host only the totals, in float64; on "webgl" also what is int32 or compares it.
        const hosted = measured.flatMap(({ plan }) => plan).filter((node) => /^(js|wasm)\./.test(node.kernel) && node.dtype !== "float64");
        check(backend === "webgl" || hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} (${node.dtype}) ${node.kernel}`).join(", ")}`);
    });
});

add("losses with weights of classes and samples train on the GPU, and on it and the CPU, as on the CPU", async ({ backend }) => {
    await withResources(backend, async ({ cpu, gpu }) => {
        const hosted = await weightedTrainingAgrees(gpu, cpu, check);
        check(hosted.length === 0, `on the host: ${hosted.join(", ")}`);
    });
});

add("the convolution layers of one, two and three axes train as on the CPU, none of their work on the host", async ({ backend }) => {
    const random = new Random(16, "convolutions");
    // 36 numbers, seen as a sequence of 12 steps of 3, as an image of 6 x 6 and as a clip of 4 frames
    // of 3 x 3: is their sum above zero?
    const samples = Array.from({ "length": 48 }, () => {
        const x = Array.from({ "length": 36 }, () => random.normal());
        return { x, "y": x.reduce((sum, value) => sum + value, 0) > 0 ? [1, 0] : [0, 1] };
    });
    const layers = () => {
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
        return { input, "output": new L.Dense({ "units": 2 }).connect(joined) };
    };
    const plan = await trainsAsOnTheCpu(backend, layers, samples, { "shape": [36], "loss": () => new gw.losses.SoftmaxCrossEntropy(), "epochs": 3, "batch": 12 }, 1e-3);
    const own = (node) => node.layer !== "" && node.layer !== "optimizer" && !/^(loss|metric):/.test(node.layer);
    const hosted = plan.nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel));
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
});

add("the pooling layers of one, two and three axes train as on the CPU, none of their work on the host", async ({ backend }) => {
    const random = new Random(18, "pooling");
    // 36 numbers, seen as a sequence of 12 steps of 3, as an image of 6 x 6 and as a clip of 4
    // frames of 3 x 3: windows that overlap, leave a rest or reach into the padding, and the
    // global ones.
    const samples = Array.from({ "length": 48 }, () => {
        const x = Array.from({ "length": 36 }, () => random.normal());
        return { x, "y": x.reduce((sum, value) => sum + value, 0) > 0 ? [1, 0] : [0, 1] };
    });
    const layers = () => {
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
        return { input, "output": new L.Dense({ "units": 2 }).connect(joined) };
    };
    const plan = await trainsAsOnTheCpu(backend, layers, samples, { "shape": [36], "loss": () => new gw.losses.SoftmaxCrossEntropy(), "epochs": 3, "batch": 12 }, 1e-3);
    const own = (node) => node.layer !== "" && node.layer !== "optimizer" && !/^(loss|metric):/.test(node.layer);
    const hosted = plan.nodes.filter((node) => own(node) && /^(js|wasm)\./.test(node.kernel));
    check(hosted.length === 0, `on the host: ${hosted.map((node) => `${node.layer} ${node.op} ${node.kernel}`).join(", ")}`);
});

add("\"auto\" passes over a software renderer, and the backend runs there when it is named", async ({ backend }) => {
    const { available, software } = probeContext(backend === "webgl2" ? 2 : 1);
    check(available, "available");
    check(await MODULES[backend].isAvailable() === true, "available when named");
    check(await MODULES[backend].isAvailable({ "auto": true }) === !software, `for "auto" on ${software ? "a software" : "a hardware"} renderer`);
});

add("removing the resource fails the calls that use it with ResourceLostError", async ({ backend }) => {
    const resource = await gw.backend.addResource({ backend });
    const input = new gw.layers.Input({ "shape": [3] });
    const model = await gw.model.create({
        "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 2 }).connect(input)], "resources": [resource],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam()
    });
    const probe = new gw.data.Tensor([1, 2, 3], [1, 3]);
    (await model.predict(probe)).dispose();
    await gw.backend.removeResource(resource);
    let failure = null;
    try {
        await model.predict(probe);
    } catch (error) {
        failure = error;
    }
    probe.dispose();
    await model.dispose();
    check(failure instanceof gw.errors.ResourceLostError, `the error: ${failure?.name}: ${failure?.message}`);
});

add("weights read from the GPU and set back, from the host or from the GPU, change no result", async ({ backend }) => {
    const resource = await gw.backend.addResource({ backend });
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

add("early stopping on the GPU ends with the best epoch's weights, bit for bit", async ({ backend }) => {
    const resource = await gw.backend.addResource({ backend });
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

add("gradients accumulated over batches train on the GPU as on the CPU, and as one large batch", async ({ backend }) => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ backend });
    try {
        await accumulatedTrainingAgrees(cpu, gpu, check);
    } finally {
        await Promise.all([cpu, gpu].map((id) => gw.backend.removeResource(id)));
    }
});

add("weights with regularizers train on the GPU as on the CPU, the terms there", async ({ backend }) => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ backend });
    try {
        await regularizedTrainingAgrees(cpu, gpu);
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
});

add("a model generates on the GPU: its decoding pass gives predict()'s scores, and those the CPU's", async ({ backend }) => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ backend });
    try {
        await generationAgrees(cpu, gpu);
    } finally {
        await Promise.all([cpu, gpu].map((id) => gw.backend.removeResource(id)));
    }
});

add("an imported ONNX model (a residual block as PyTorch exports one) predicts and trains on the GPU as on the CPU", async ({ backend }) => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    const gpu = await gw.backend.addResource({ backend });
    try {
        await onnxTrainingAgrees(cpu, gpu);
    } finally {
        await gw.backend.removeResource(gpu);
        await gw.backend.removeResource(cpu);
    }
});
