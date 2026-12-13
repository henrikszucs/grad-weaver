// Imported ONNX models for the tests of several categories: a residual block as PyTorch exports
// one (Conv, BatchNormalization, ReLU, MaxPool, Conv, Add, GlobalAveragePool, Flatten, Gemm, an
// image channels first), and the check that an imported model predicts and trains on a GPU as on
// the CPU. Free of Node.

import gw from "../../src/index.js";
import { agree } from "../cases/webgpu/checks.js";
import { attribute, onnxFile } from "./onnx-files.js";

const values = (count, scale) => Float32Array.from({ "length": count }, (_, index) => Math.cos(index * scale) / 3);

/** The bytes of model.onnx of a residual block, its input "image" [batch, 3, 8, 8], its output "scores" [batch, 2]. */
export async function residualFile() {
    const files = await onnxFile({
        "inputs": [{ "name": "image", "dtype": "float32", "dims": ["batch", 3, 8, 8] }],
        "outputs": [{ "name": "scores", "dtype": "float32", "dims": ["batch", 2] }],
        "build": (graph) => {
            const pads = { "kernel_shape": attribute.ints([3, 3]), "pads": attribute.ints([1, 1, 1, 1]) };
            const conv1 = graph.node("Conv", ["image", graph.variable("conv1.weight", [4, 3, 3, 3], "float32", async () => values(108, 0.7))], pads);
            const norm = graph.node("BatchNormalization", [conv1, ...["weight", "bias", "running_mean", "running_var"].map((name, index) => graph.variable(`bn1.${name}`, [4], "float32", async () => values(4, index + 1).map((value) => (index === 3 ? 1 + value * value : value))))]);
            const pooled = graph.node("MaxPool", [graph.node("Relu", [norm])], { "kernel_shape": attribute.ints([2, 2]), "strides": attribute.ints([2, 2]) });
            const conv2 = graph.node("Conv", [pooled, graph.variable("conv2.weight", [4, 4, 3, 3], "float32", async () => values(144, 0.3)), graph.variable("conv2.bias", [4], "float32", async () => values(4, 2))], pads);
            const joined = graph.node("Relu", [graph.node("Add", [conv2, pooled])]);
            const flat = graph.node("Flatten", [graph.node("GlobalAveragePool", [joined])]);
            graph.node("Gemm", [flat, graph.variable("fc.weight", [2, 4], "float32", async () => values(8, 1.9)), graph.variable("fc.bias", [2], "float32", async () => values(2, 0.4))], { "transB": attribute.int(1) }, { "named": "scores" });
        }
    });
    return files["model.onnx"];
}

/** Images [count, 3, 8, 8] and targets [count, 2] of the residual block, as a dataset of `batch`. */
export function residualDataset(count = 8, batch = 4) {
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(Float32Array.from({ "length": 192 }, (_, at) => Math.sin(at * 0.37 + index)), [3, 8, 8]),
        "y": new gw.data.Tensor(index % 2 === 0 ? [1, 0] : [0, 1], [2])
    }), { batch });
    dataset.add(...Array.from({ "length": count }, (_, index) => index));
    return dataset;
}

/**
 * The residual block imported onto `resources` (with `distribution`), trained `epochs` on
 * residualDataset(): { losses, predictions, weights } (the weights by name, as numbers).
 */
export async function trainResidual({ resources, distribution, epochs = 2 } = {}) {
    const model = await gw.model.import(await residualFile(), {
        resources, distribution, "losses": [new gw.losses.SoftmaxCrossEntropy()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1 })
    });
    const losses = [];
    await model.fit(residualDataset(), { epochs, "callbacks": { "onEpochEnd": (epoch, logs) => losses.push(logs.losses.train[0]) } });
    const x = new gw.data.Tensor(Float32Array.from({ "length": 384 }, (_, at) => Math.cos(at * 0.11)), [2, 3, 8, 8]);
    const predicted = await model.predict(x);
    const predictions = [...await predicted.data()];
    const read = await model.getWeights();
    const weights = {};
    for (const [name, tensor] of Object.entries(read)) {
        weights[name] = [...await tensor.data()];
        tensor.dispose();
    }
    [x, predicted].forEach((tensor) => tensor.dispose());
    await model.dispose();
    return { losses, predictions, weights };
}

/** That the residual block imported predicts and trains on `gpu` as on `cpu`, within float32 precision. */
export async function onnxTrainingAgrees(cpu, gpu) {
    const [onCpu, onGpu] = [await trainResidual({ "resources": [cpu] }), await trainResidual({ "resources": [gpu] })];
    agree([...onGpu.losses, ...onGpu.predictions], [...onCpu.losses, ...onCpu.predictions], "float64", 1e-4, "losses and predictions");
    agree(Object.values(onGpu.weights).flat(), Object.values(onCpu.weights).flat(), "float64", 1e-4, "weights");
}
