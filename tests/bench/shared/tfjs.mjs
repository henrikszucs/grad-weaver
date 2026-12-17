// Trains a benchmark of tests/bench/ in TensorFlow.js, as compare.mjs asks (see references.mjs):
// the model of workloads.mjs, with GradWeaver's initializers and optimizer settings, trained with
// model.fit() on its WebGPU backend (in Node through Dawn, the webgpu package) and on its CPU
// backend (plain JavaScript, one thread). Prints one line of JSON per device, as reference.py.
// Its Layers API has no MultiHeadAttention, so the Transformer is not measured, and its CPU
// backend takes over a minute per step of cifar10-cnn, so it does not train the convolutional
// networks.
//
//   node tests/bench/shared/tfjs.mjs <folder> [--devices cpu,gpu]
//
// TensorFlow.js is not a dependency: npm install --no-save @tensorflow/tfjs @tensorflow/tfjs-backend-webgpu

import { readFile } from "node:fs/promises";
import path from "node:path";
import { median } from "./gradweaver.mjs";

const emit = (line) => console.log(JSON.stringify(line));
const [folder, ...rest] = process.argv.slice(2);
const devices = rest[0] === "--devices" ? rest[1].split(",") : ["cpu", "gpu"];

let tf;
try {
    // Its WebGPU backend looks for navigator.gpu, which the webgpu package gives Node.
    try {
        const { create, globals } = await import("webgpu");
        Object.assign(globalThis, globals);
        Object.defineProperty(globalThis.navigator, "gpu", { "value": create([]), "configurable": true });
    } catch {
        // No WebGPU here: the CPU only.
    }
    tf = await import("@tensorflow/tfjs");
    await import("@tensorflow/tfjs-backend-webgpu").catch(() => null);
} catch (error) {
    emit({ "framework": "TensorFlow.js", "error": `not installed (${error.code ?? error.message})` });
    process.exit(0);
}

const spec = JSON.parse(await readFile(path.join(folder, "spec.json"), "utf8"));
async function array(name) {
    const { dtype, shape } = spec.arrays[name];
    const bytes = await readFile(path.join(folder, `${name}.bin`));
    const Type = dtype === "int32" ? Int32Array : Float32Array;
    return { "values": new Type(bytes.buffer, bytes.byteOffset, bytes.byteLength / Type.BYTES_PER_ELEMENT), shape };
}

// The model of workloads.mjs: 3 x 3 convolutions ("same", relu) each with 2 x 2 max pooling, if
// any, then Dense layers; He-normal kernels (untruncated, as GradWeaver's: TensorFlow.js's
// "heNormal" is truncated), zero biases; Adam with a learning rate of 0.001.
function modelOf() {
    const { benchmark, shape, outputs, kind } = spec;
    const model = tf.sequential();
    let first = true;
    const input = () => (first ? ((first = false), { "inputShape": shape }) : {});
    const heNormal = (fanIn) => tf.initializers.randomNormal({ "mean": 0, "stddev": Math.sqrt(2 / fanIn) });
    // The values that reach the next layer: [height, width, channels] of an image, or features.
    let [height, width, channels] = shape.length === 3 ? shape : [1, 1, shape[0]];
    for (const filters of benchmark.filters ?? []) {
        model.add(tf.layers.conv2d({ ...input(), filters, "kernelSize": 3, "padding": "same", "activation": "relu", "kernelInitializer": heNormal(9 * channels) }));
        model.add(tf.layers.maxPooling2d({ "poolSize": 2 }));
        [height, width, channels] = [height / 2, width / 2, filters];
    }
    if (benchmark.filters) {
        model.add(tf.layers.flatten());
    }
    let features = height * width * channels;
    for (const units of benchmark.hidden) {
        model.add(tf.layers.dense({ ...input(), units, "activation": "relu", "kernelInitializer": heNormal(features) }));
        features = units;
    }
    model.add(tf.layers.dense({ "units": outputs, "kernelInitializer": heNormal(features) }));
    // Classes: softmax cross-entropy of the scores against one-hot targets, as GradWeaver's.
    const loss = kind === "regression" ? "meanSquaredError" : (truths, scores) => tf.losses.softmaxCrossEntropy(truths, scores);
    model.compile({ "optimizer": tf.train.adam(0.001, 0.9, 0.999, 1e-7), loss });
    return model;
}

async function measure() {
    const { benchmark, kind, outputs, steps, warmup, runs } = spec;
    const [trainX, trainY, testX, testY] = await Promise.all(["trainX", "trainY", "testX", "testY"].map(array));
    const x = tf.tensor(trainX.values, trainX.shape);
    const y = tf.tensor(trainY.values, trainY.shape);
    const model = modelOf();
    const batch = benchmark.batch;
    const part = (tensor, from, to) => tensor.slice(from * batch, (to - from) * batch);
    const [warmX, warmY, timedX, timedY] = [part(x, 0, warmup), part(y, 0, warmup), part(x, warmup, steps), part(y, warmup, steps)];
    await model.fit(warmX, warmY, { "batchSize": batch, "epochs": 1, "shuffle": true, "verbose": 0 });
    const times = [];
    for (let run = 0; run < runs; run++) {
        const start = performance.now();
        await model.fit(timedX, timedY, { "batchSize": batch, "epochs": 1, "shuffle": true, "verbose": 0 });
        times.push((performance.now() - start) / (steps - warmup));
    }
    const answers = await model.predict(tf.tensor(testX.values, testX.shape)).data();
    let result;
    if (kind === "regression") {
        result = { "meanAbsoluteError": testY.values.reduce((sum, truth, index) => sum + Math.abs(answers[index] - truth), 0) / testY.values.length * 100000 };
    } else {
        // The test targets are one-hot rows.
        const best = (values, row) => {
            const scores = values.subarray(row * outputs, (row + 1) * outputs);
            return scores.indexOf(Math.max(...scores));
        };
        const rows = testY.values.length / outputs;
        let right = 0;
        for (let row = 0; row < rows; row++) {
            right += best(answers, row) === best(testY.values, row) ? 1 : 0;
        }
        result = { "accuracy": right / rows };
    }
    tf.disposeVariables();
    tf.dispose([x, y, warmX, warmY, timedX, timedY]);
    const msPerStep = median(times);
    return { msPerStep, "samplesPerSecond": batch / msPerStep * 1000, result };
}

for (const [device, backend, threads] of [["gpu", "webgpu", null], ["cpu", "cpu", 1]]) {
    if (!devices.includes(device)) {
        continue;
    }
    const described = { "framework": "TensorFlow.js", "version": tf.version.tfjs, "device": backend, threads };
    if (spec.kind === "tokens") {
        emit({ ...described, "error": "its Layers API has no MultiHeadAttention" });
        continue;
    }
    if (backend === "cpu" && spec.benchmark.filters) {
        emit({ ...described, "error": "not measured: over a minute per step of a convolutional network" });
        continue;
    }
    try {
        if (!(await tf.setBackend(backend))) {
            throw new Error(`no ${backend} backend here`);
        }
        await tf.ready();
        emit({ ...described, ...await measure() });
    } catch (error) {
        emit({ ...described, "error": error.message });
    }
}
