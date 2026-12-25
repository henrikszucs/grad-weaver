// The models of the cases of 16-bit training end to end: a residual network (convolutions, batch
// normalization, ReLU, residual sums, a block that halves the image with a 1 x 1 shortcut,
// pooling) and a small Transformer (causal attention, layer normalization, GELU, dropout, an
// output layer tied to its embedding); and `mixedTrainingAgrees()`, which trains one in float32,
// bfloat16 and float16 (`compile.precision`) on the CPU and on a GPU and compares the two: the
// losses within the rules of the precision, the products, convolutions and attention in its
// dtype, and on the matrix units where the device has them; in float16, with loss scaling, whose
// scale ends where the CPU's does. Free of Node.

import gw from "../../src/index.js";
import { listKernels } from "../../src/backend/kernels.js";
import { getResource } from "../../src/backend/registry.js";
import { Random } from "../../src/core/random.js";
import { openModelFile } from "../../src/model/file/reader.js";
import { agree, check, gpuBackend } from "../cases/webgpu/checks.js";
import { exportBytes } from "./models.js";

export const PRECISIONS = ["float32", "bfloat16", "float16"];

// 34 samples in batches of 16: a last batch of 2, smaller than the others, whose groups are
// smaller than a workgroup (a batch normalization's 2 x 4 x 4 values a channel after the strided
// block, a layer normalization's 32).
const SAMPLES = 34;
const BATCH = 16;
const EPOCHS = 3;

// How far the GPU's results may be from the CPU's, relative (absolute below 1). In float32,
// within float32's precision. A 16-bit model's GPU adds up in another order, so a value rounded
// to 16 bits may land a step away, which training carries on: the losses of three epochs and the
// evaluation after them within 1e-2 (at most 1.1e-3 measured, on "webgpu", "vulkan", "cuda" and
// lavapipe), one forward pass, the evaluation before training, within 1e-3 (2.2e-5 measured).
const LOSSES = { "float32": 1e-4, "bfloat16": 1e-2, "float16": 1e-2 };
const FORWARD = { "float32": 1e-5, "bfloat16": 1e-3, "float16": 1e-3 };

const compileOf = (precision) => (precision === "float32" ? undefined : { precision });

// Which quadrant of an 8 x 8 image of 3 channels holds a bright patch of 3 x 3 in one of the
// colours: 4 classes.
function images() {
    const random = new Random(21, "residual");
    return Array.from({ "length": SAMPLES }, () => {
        const quadrant = random.below(4);
        const colour = random.below(3);
        const pixels = Array.from({ "length": 8 * 8 * 3 }, () => random.uniform() * 0.3);
        const top = (quadrant >> 1) * 4 + random.below(2);
        const left = (quadrant & 1) * 4 + random.below(2);
        for (let dy = 0; dy < 3; dy++) {
            for (let dx = 0; dx < 3; dx++) {
                pixels[((top + dy) * 8 + left + dx) * 3 + colour] = 1;
            }
        }
        return { pixels, quadrant };
    });
}

// The residual network: a stem of 16 channels from an image of 3, a block of two convolutions and
// a residual sum, a block that halves the image (a strided convolution, a 1 x 1 one on the
// shortcut), max pooling, global average pooling, the scores. The averages of the batch
// normalizations follow the batches within the few steps (a momentum of 0.9), so that an
// evaluation after training normalizes much as training did.
function residualModel(resource, precision) {
    const L = gw.layers;
    const he = (seed) => new gw.initializers.HeNormal({ seed });
    const conv = (filters, seed, options = {}) => new L.Conv2D({ filters, "kernelSize": 3, "padding": "same", "useBias": false, "kernelInitializer": he(seed), ...options });
    const normal = () => new L.BatchNormalization({ "momentum": 0.9 });
    const input = new L.Input({ "shape": [8, 8, 3] });
    const stem = new L.ReLU().connect(normal().connect(conv(16, 1).connect(input)));
    const inner = new L.ReLU().connect(normal().connect(conv(16, 2).connect(stem)));
    const block = new L.ReLU().connect(new L.Add().connect(stem, normal().connect(conv(16, 3).connect(inner))));
    const halved = new L.ReLU().connect(normal().connect(conv(32, 4, { "strides": 2 }).connect(block)));
    const shortcut = normal().connect(new L.Conv2D({ "filters": 32, "kernelSize": 1, "strides": 2, "useBias": false, "kernelInitializer": he(6) }).connect(block));
    const down = new L.ReLU().connect(new L.Add().connect(shortcut, normal().connect(conv(32, 5).connect(halved))));
    const pooled = new L.GlobalAveragePooling2D().connect(new L.MaxPooling2D().connect(down));
    const scores = new L.Dense({ "units": 4, "kernelInitializer": he(7) }).connect(pooled);
    return gw.model.create({
        "inputs": [input], "outputs": [scores], "resources": [resource], "compile": compileOf(precision),
        "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 })
    });
}

function residualDataset(samples) {
    const dataset = new gw.data.Dataset(async ({ pixels, quadrant }) => ({
        "x": new gw.data.Tensor(pixels, [8, 8, 3]),
        "y": new gw.data.Tensor([0, 1, 2, 3].map((index) => (index === quadrant ? 1 : 0)), [4])
    }), { "batch": BATCH });
    dataset.add(...samples);
    return dataset;
}

// The Transformer's tokens: sequences of 16 of 24, none 0.
const STEPS = 16;
const VOCABULARY = 24;

function sequences() {
    const random = new Random(22, "transformer");
    return Array.from({ "length": SAMPLES }, () => Array.from({ "length": STEPS }, () => 1 + random.below(VOCABULARY - 1)));
}

// A block of a Transformer as GPT-2 has it: layer normalization before causal attention of 2
// heads of 16 (a size the matrix units take), with dropout in its weights where
// `attentionDropout` is above 0, a residual sum, layer normalization before a feed-forward part
// with GELU and dropout, a residual sum, and the scores from a Dense tied to the embedding.
function transformerModel(resource, precision, { attentionDropout = 0 }) {
    const L = gw.layers;
    const glorot = (seed) => new gw.initializers.GlorotUniform({ seed });
    const tokens = new L.Input({ "shape": [STEPS], "dtype": "int32" });
    const table = new L.Embedding({ "inputDim": VOCABULARY, "outputDim": 32, "embeddingsInitializer": new gw.initializers.RandomNormal({ "stddev": 0.5, "seed": 1 }) });
    const embedded = new L.PositionEmbedding().connect(table.connect(tokens));
    const attention = new L.MultiHeadAttention({ "name": "attention", "heads": 2, "keyDim": 16, "causal": true, "dropout": attentionDropout, "kernelInitializer": glorot(2) });
    const attended = new L.Add().connect(embedded, attention.connect(new L.LayerNormalization().connect(embedded)));
    const hidden = new L.Dense({ "units": 64, "activation": "gelu", "kernelInitializer": glorot(3) }).connect(new L.LayerNormalization().connect(attended));
    const back = new L.Dense({ "units": 32, "kernelInitializer": glorot(4) }).connect(new L.Dropout({ "rate": 0.1, "seed": 5 }).connect(hidden));
    const summed = new L.Add().connect(attended, back);
    const scores = new L.Dense({ "units": VOCABULARY, "tiedTo": table, "useBias": false }).connect(new L.LayerNormalization().connect(summed));
    return gw.model.create({
        "inputs": [tokens], "outputs": [scores], "resources": [resource], "compile": compileOf(precision),
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy()], "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.003 })
    });
}

// Each token is to be predicted from the one two steps before it (class 0 for the first two).
function transformerDataset(samples) {
    const dataset = new gw.data.Dataset(async (sequence) => ({
        "x": new gw.data.Tensor(sequence, [STEPS], { "dtype": "int32" }),
        "y": new gw.data.Tensor(sequence.map((_, step) => (step < 2 ? 0 : sequence[step - 2])), [STEPS], { "dtype": "int32" })
    }), { "batch": BATCH });
    dataset.add(...samples);
    return dataset;
}

// Each network: its samples, model and dataset, and the ops its plan must hold in the precision's
// dtype, given the options (attention's own op only without dropout in it: with dropout it is
// attentionDropout, which the matrix units do not take).
const NETWORKS = {
    "residual": { "samples": images, "model": residualModel, "dataset": residualDataset, "products": () => ["conv2d", "conv2dTranspose", "conv2dKernelGradient"] },
    "transformer": {
        "samples": sequences, "model": transformerModel, "dataset": transformerDataset,
        "products": ({ attentionDropout = 0 }) => ["matmul", "matmulTransposed", ...(attentionDropout > 0 ? [] : ["attention", "attentionGrad"])]
    }
};

// The loss scale a model's optimizer ends with (model/build/loss-scale.js), or null without one.
async function lossScaleOf(model) {
    let scale = null;
    await (await openModelFile(await exportBytes(model, { "optimizer": true }))).read((key, values) => {
        if (key === "optimizer:optimizer/lossScale") {
            [scale] = values;
        }
    });
    return scale;
}

// A network trained on a resource in a precision: its evaluation before and after training, the
// losses of each epoch, its plan and its loss scale.
async function trained(network, samples, resource, precision, options) {
    const model = await network.model(resource, precision, options);
    try {
        const before = (await model.evaluate(network.dataset(samples))).losses[0];
        const losses = (await model.fit(network.dataset(samples), { "epochs": EPOCHS })).map((log) => log.losses.train[0]);
        const after = (await model.evaluate(network.dataset(samples))).losses[0];
        return { before, losses, after, "plan": model.plan(), "scale": await lossScaleOf(model) };
    } finally {
        await model.dispose();
    }
}

// Checks a GPU's plan: each of `ops` in `precision`, and on the matrix units where the backend has
// a kernel of theirs for the op and the dtype, and the device the features it requires. Without
// them, 16-bit attention runs as its parts (its other kernels calculate in float32 alone), whose
// weights a causal mask makes float32 (scoresDType() of ops/definitions/composite/attention.js),
// as on the CPU, and so the products that read them: the attention layer's products and the
// gradient's are then left out.
function checkProducts(plan, ops, precision, resource, label) {
    const { device } = getResource(resource);
    const matricesOf = (op) => {
        const matrices = listKernels(gpuBackend.name, op).find((kernel) => kernel.name.endsWith(`.${precision}Matrices`));
        return matrices !== undefined && matrices.requires.every((feature) => device.features.has(feature)) ? matrices.name : null;
    };
    const asParts = precision !== "float32" && ops.includes("attention") && matricesOf("attention") === null;
    for (const op of ops) {
        if (asParts && op.startsWith("attention")) {
            continue;
        }
        const nodes = plan.nodes.filter((node) => node.op === op && !(asParts && (node.layer === "attention" || node.layer === "")));
        check(nodes.length > 0 && nodes.every((node) => node.dtype === precision), `${label}: ${op} in ${precision}: ${nodes.map((node) => `${node.dtype} (${node.layer || "gradient"})`).join(", ")}`);
        const matrices = matricesOf(op);
        if (matrices !== null) {
            check(nodes.some((node) => node.kernel === matrices), `${label}: ${op} on the matrix units: ${nodes.map((node) => node.kernel).join(", ")}`);
        }
    }
}

/**
 * Trains the network of `kind` ("residual" or "transformer", with `options.attentionDropout`)
 * in float32, bfloat16 and float16 on the CPU (`cpu`) and on a GPU (`gpu`, a resource of the
 * backend that the cases run on) from the same weights, and checks that the GPU's agree with the
 * CPU's within the rules of each precision, and its plan.
 */
export async function mixedTrainingAgrees(cpu, gpu, kind, options = {}) {
    const { tensors } = gw.memory();
    const network = NETWORKS[kind];
    const samples = network.samples();
    for (const precision of PRECISIONS) {
        const label = `${kind} in ${precision}`;
        const reference = await trained(network, samples, cpu, precision, options);
        const result = await trained(network, samples, gpu, precision, options);
        check(reference.losses.at(-1) < reference.losses[0], `${label}: the loss falls: ${reference.losses}`);
        agree([result.before], [reference.before], "float64", FORWARD[precision], `${label}: the evaluation before training`);
        agree(result.losses, reference.losses, "float64", LOSSES[precision], `${label}: the losses of each epoch`);
        agree([result.after], [reference.after], "float64", LOSSES[precision], `${label}: the evaluation after training`);
        checkProducts(result.plan, network.products(options), precision, gpu, label);
        // Loss scaling ("auto") where the model calculates in float16, its steps skipped as the CPU's.
        check((reference.scale !== null) === (precision === "float16"), `${label}: a loss scale only in float16: ${reference.scale}`);
        check(result.scale === reference.scale, `${label}: the loss scale ${result.scale}, the CPU's ${reference.scale}`);
    }
    check(gw.memory().tensors === tensors, `${gw.memory().tensors - tensors} tensor(s) left behind`);
}
