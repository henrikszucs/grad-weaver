// Times inference of a benchmark of tests/bench/ in TensorFlow.js, as inference.mjs asks (see
// inference_reference.py, which times the others the same way): the model of workloads.mjs
// (He-normal kernels, zero biases), a call being model.predict() of a batch from host memory and
// its scores read back, on its WebGPU backend (in Node through Dawn, the webgpu package) and on
// its CPU backend (plain JavaScript, one thread). Prints one line of JSON per device and batch
// size. Its Layers API has no MultiHeadAttention, so the Transformer is not measured, and its CPU
// backend takes seconds per call of a convolutional network, so it does not run those.
//
//   node tests/bench/inference/inference-tfjs.mjs <folder> [--devices cpu,gpu]
//
// TensorFlow.js is not a dependency: npm install --no-save @tensorflow/tfjs @tensorflow/tfjs-backend-webgpu

import { readFile } from "node:fs/promises";
import path from "node:path";
import { median } from "../shared/gradweaver.mjs";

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
const bytes = await readFile(path.join(folder, "inputs.bin"));
const inputs = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);

// The model of workloads.mjs: 3 x 3 convolutions ("same", relu) each with 2 x 2 max pooling, if
// any, then Dense layers.
function modelOf() {
    const { benchmark, shape, outputs } = spec;
    const model = tf.sequential();
    let first = true;
    const input = () => (first ? ((first = false), { "inputShape": shape }) : {});
    const heNormal = (fanIn) => tf.initializers.randomNormal({ "mean": 0, "stddev": Math.sqrt(2 / fanIn) });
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
    return model;
}

// The median milliseconds of a call, after the calls that are not timed.
async function timed(call) {
    for (let index = 0; index < spec.warmup; index++) {
        await call();
    }
    // Passes until two in a row agree (spec.settle), not timed either.
    const pass = async () => {
        const start = performance.now();
        for (let index = 0; index < spec.calls; index++) {
            await call();
        }
        return (performance.now() - start) / spec.calls;
    };
    for (let count = 0, last = await pass(); count < spec.settle.most; count++) {
        const next = await pass();
        if (Math.abs(next - last) <= spec.settle.tolerance * last) {
            break;
        }
        last = next;
    }
    const times = [];
    for (let run = 0; run < spec.runs; run++) {
        const start = performance.now();
        for (let index = 0; index < spec.calls; index++) {
            await call();
        }
        times.push((performance.now() - start) / spec.calls);
    }
    return median(times);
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
        emit({ ...described, "error": "not measured: seconds per call of a convolutional network" });
        continue;
    }
    try {
        if (!(await tf.setBackend(backend))) {
            throw new Error(`no ${backend} backend here`);
        }
        await tf.ready();
        const model = modelOf();
        const size = spec.shape.reduce((a, b) => a * b, 1);
        for (const batch of spec.batches) {
            const values = inputs.subarray(0, batch * size);
            const msPerCall = await timed(async () => {
                const x = tf.tensor(values, [batch, ...spec.shape]);
                const scores = model.predict(x);
                await scores.data();
                tf.dispose([x, scores]);
            });
            emit({ ...described, batch, msPerCall, "samplesPerSecond": batch / msPerCall * 1000, "parameters": model.countParams() });
        }
        model.dispose();
    } catch (error) {
        emit({ ...described, "error": error.message });
    }
}
