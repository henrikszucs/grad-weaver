// The libraries the speed demo compares, behind one shape: each opens a model of speed-runs.js's
// MODELS with given starting weights on one of its backends, as a session that predicts a batch
// from host memory to scores in host memory, trains (where the library can), and is freed.
// Each library gets its data its usual way: GradWeaver a Dataset that keeps the samples where the
// model trains (cacheMemory), TensorFlow.js tensors of all of them, already on its backend.

import { onnxRuntime, tensorflow, TENSORFLOW_VERSION, ONNX_VERSION } from "./speed-cdn.js";
import { onnxModel } from "./speed-onnx.js";
import { sizeOf } from "./speed-runs.js";

// Adam with a learning rate of 0.001 and softmax cross-entropy, as the benchmarks train.
const LEARNING_RATE = 0.001;

// GradWeaver itself, the site's copy; each run makes the resources it needs, not library.js's.
async function gradweaver() {
    return (await import("../../lib/gradweaver.mjs")).default;
}

// GradWeaver: its model of a speed-runs.js model, its weights set to `weights`; with `single`,
// its products sum in float32 on the CPU, as the other libraries' do (it sums in float64 unless
// told: the compile option accumulate).
async function openGradWeaver(backend, model, weights, { single = false } = {}) {
    const gw = await gradweaver();
    const cpu = backend === "wasm" || backend === "js";
    const resource = await gw.backend.addResource({ backend, ...(cpu ? { "options": { "threads": 1 } } : {}) });
    const { layers } = gw;
    const input = new layers.Input({ "shape": model.shape });
    let last = input;
    for (const filters of model.filters ?? []) {
        last = new layers.MaxPooling2D().connect(new layers.Conv2D({ filters, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(last));
    }
    if (model.filters) {
        last = new layers.Flatten().connect(last);
    }
    for (const units of model.hidden) {
        last = new layers.Dense({ units, "activation": "relu" }).connect(last);
    }
    const output = new layers.Dense({ "units": model.outputs }).connect(last);
    let net = null;
    let dataset = null;
    try {
        net = await gw.model.create({
            "inputs": [input],
            "outputs": [output],
            "losses": [new gw.losses.SoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": LEARNING_RATE }),
            "resources": [resource],
            ...(single ? { "compile": { "accumulate": "float32" } } : {})
        });
        const names = net.summary().layers.flatMap((layer) => layer.weights.map((weight) => weight.name));
        const tensors = Object.fromEntries(names.map((name, index) => [name, new gw.data.Tensor(weights[index].values, weights[index].shape)]));
        await net.setWeights(tensors, { "strict": true });
        Object.values(tensors).forEach((tensor) => tensor.dispose());
    } catch (error) {
        await net?.dispose();
        await gw.backend.removeResource(resource);
        throw error;
    }
    const size = sizeOf(model);
    return {
        "predict": async (values, batch) => {
            const x = new gw.data.Tensor(values, [batch, ...model.shape]);
            const scores = await net.predict(x);
            const result = await scores.data();
            x.dispose();
            scores.dispose();
            return result;
        },
        "prepare": (samples, batch) => {
            const count = samples.y.length / model.outputs;
            dataset = new gw.data.Dataset(async (index) => ({
                "x": new gw.data.Tensor(samples.x.subarray(index * size, (index + 1) * size), model.shape),
                "y": new gw.data.Tensor(samples.y.subarray(index * model.outputs, (index + 1) * model.outputs), [model.outputs])
            }), { batch, "cacheMemory": { "host": "512MB", "gpu": "512MB" } });
            dataset.add(...Array.from({ "length": count }, (_, index) => index));
        },
        "epoch": (signal) => net.fit(dataset, { "epochs": 1, signal }),
        "dispose": async () => {
            dataset?.dispose();
            await net.dispose();
            await gw.backend.removeResource(resource);
        }
    };
}

// TensorFlow.js: the same model with its Layers API, its weights set to `weights`.
async function openTensorflow(backend, model, weights) {
    const tf = await tensorflow(backend);
    if (!(await tf.setBackend(backend))) {
        throw new Error(`TensorFlow.js could not start its ${backend} backend.`);
    }
    await tf.ready();
    const net = tf.sequential();
    let first = { "inputShape": model.shape };
    for (const filters of model.filters ?? []) {
        net.add(tf.layers.conv2d({ ...first, filters, "kernelSize": 3, "padding": "same", "activation": "relu", "kernelInitializer": "zeros" }));
        net.add(tf.layers.maxPooling2d({ "poolSize": 2 }));
        first = {};
    }
    if (model.filters) {
        net.add(tf.layers.flatten());
    }
    for (const units of model.hidden) {
        net.add(tf.layers.dense({ ...first, units, "activation": "relu", "kernelInitializer": "zeros" }));
        first = {};
    }
    net.add(tf.layers.dense({ ...first, "units": model.outputs, "kernelInitializer": "zeros" }));
    const tensors = weights.map(({ shape, values }) => tf.tensor(values, shape));
    net.setWeights(tensors);
    tf.dispose(tensors);
    net.compile({ "optimizer": tf.train.adam(LEARNING_RATE, 0.9, 0.999, 1e-7), "loss": (truths, scores) => tf.losses.softmaxCrossEntropy(truths, scores) });
    let data = null;
    let batchSize = 1;
    return {
        "predict": async (values, batch) => {
            const x = tf.tensor(values, [batch, ...model.shape]);
            const scores = net.predict(x);
            const result = await scores.data();
            tf.dispose([x, scores]);
            return result;
        },
        "prepare": (samples, batch) => {
            const count = samples.y.length / model.outputs;
            data = [tf.tensor(samples.x, [count, ...model.shape]), tf.tensor(samples.y, [count, model.outputs])];
            batchSize = batch;
        },
        // fit() takes no signal: a run stops between epochs.
        "epoch": () => net.fit(data[0], data[1], { batchSize, "epochs": 1, "shuffle": false, "verbose": 0 }),
        "dispose": async () => {
            net.optimizer?.dispose();
            net.dispose();
            tf.dispose(data ?? []);
        }
    };
}

// ONNX Runtime Web: the same model as an ONNX file (speed-onnx.js). It cannot train in a browser.
async function openOnnx(backend, model, weights) {
    const ort = await onnxRuntime(backend);
    const session = await ort.InferenceSession.create(onnxModel(model, weights), { "executionProviders": [backend], "graphOptimizationLevel": "all" });
    return {
        "predict": async (values, batch) => {
            const x = new ort.Tensor("float32", values, [batch, ...model.shape]);
            const { scores } = await session.run({ x });
            const result = await scores.getData();
            scores.dispose();
            return result;
        },
        "dispose": () => session.release()
    };
}

async function webgpu() {
    try {
        return await navigator.gpu?.requestAdapter() != null;
    } catch {
        return false;
    }
}

const webgl = (version) => document.createElement("canvas").getContext(version) !== null;

/**
 * The libraries, in the order shown: each with its backends ({ id, label, available(), slow:
 * unticked at first, since a convolutional network takes seconds a step there; cpu), whether it
 * trains, its version, and open(backend, model, weights, options) to a session.
 */
export const LIBRARIES = [
    {
        "id": "gradweaver",
        "name": "GradWeaver",
        "trains": true,
        "version": async () => (await gradweaver()).version,
        "backends": [
            { "id": "webgpu", "label": "WebGPU", "available": webgpu },
            { "id": "webgl2", "label": "WebGL 2", "available": () => webgl("webgl2") },
            { "id": "wasm", "label": "WebAssembly", "available": () => true, "cpu": true },
            { "id": "js", "label": "JavaScript", "available": () => true, "slow": true, "cpu": true }
        ],
        "open": openGradWeaver
    },
    {
        "id": "tfjs",
        "name": "TensorFlow.js",
        "trains": true,
        "version": async () => TENSORFLOW_VERSION,
        "backends": [
            { "id": "webgpu", "label": "WebGPU", "available": webgpu },
            { "id": "webgl", "label": "WebGL", "available": () => webgl("webgl2") || webgl("webgl") },
            { "id": "wasm", "label": "WebAssembly", "available": () => true },
            { "id": "cpu", "label": "JavaScript", "available": () => true, "slow": true }
        ],
        "open": openTensorflow
    },
    {
        "id": "onnx",
        "name": "ONNX Runtime Web",
        "trains": false,
        "version": async () => ONNX_VERSION,
        "backends": [
            { "id": "webgpu", "label": "WebGPU", "available": webgpu },
            { "id": "wasm", "label": "WebAssembly", "available": () => true }
        ],
        "open": openOnnx
    }
];
