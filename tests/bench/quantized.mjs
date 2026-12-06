// What quantized files cost: models trained in float32, exported with { "quantize": "int8" } and
// { "quantize": "int4" } (codes with a scale per channel of the last axis, src/model/quantize.js)
// and loaded again, each measured on the same test samples: its accuracy, its mean loss, and the
// test samples it gives another class than the float32 model does. The baseline of
// docs/plans/2026-12-06-integer-weights.md (step 1), against which training through the rounding
// is measured.
//
//   node tests/bench/quantized.mjs                       the tutorial's classifier, mnist, mnist-cnn and cifar10-cnn
//   node tests/bench/quantized.mjs mnist tutorial        only these (any image benchmark of workloads.mjs)
//   node tests/bench/quantized.mjs --epochs 3            epochs of training (default: each model's, in EPOCHS)
//   node tests/bench/quantized.mjs --seeds 3             models of seeds 0, 1 and 2 (default 1: seed 0)
//   node tests/bench/quantized.mjs --backend js          "js" or "wasm" (default): their results are the same
//   node tests/bench/quantized.mjs --threads 8           threads of the backend (default 8)
//   node tests/bench/quantized.mjs --json results.json   also writes the results as JSON
//
// It runs the built library (dist/). "tutorial" is the classifier of
// examples/getting-started/08-smaller-models.mjs on its made-up data, measured on its validation
// samples; with seed 0 it is that model. The others are the benchmarks of workloads.mjs, trained
// on their whole training sets and measured on their whole test sets. A seed draws the kernels
// (He-normal, as by default) and orders the training samples (shuffled, but the tutorial's).

import { writeFile } from "node:fs/promises";
import gw from "gradweaver";
import { isDownloaded, load } from "../../datasets/index.mjs";
import { BENCHMARKS, randomNumbers } from "./workloads.mjs";

const EPOCHS = { "tutorial": 10, "mnist": 5, "mnist-cnn": 3, "cifar10-cnn": 10 };
const DTYPES = ["int8", "int4"];
// The models: the tutorial's, and the benchmarks on images.
const IMAGES = new Set(["mnist", "fashion-mnist", "cifar10", "cifar100"]);
const MODELS = ["tutorial", ...Object.keys(BENCHMARKS).filter((name) => IMAGES.has(BENCHMARKS[name].dataset))];
// Test samples per predict().
const CHUNK = 500;

function parseOptions(args) {
    /** @type {{ names: string[], epochs: number | null, seeds: number, backend: string, threads: number, json: string | null }} */
    const options = { "names": [], "epochs": null, "seeds": 1, "backend": "wasm", "threads": 8, "json": null };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--epochs" || arg === "--seeds" || arg === "--threads") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--backend" || arg === "--json") {
            options[arg.slice(2)] = args[++index];
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else if (!MODELS.includes(arg)) {
            throw new Error(`There is no model "${arg}". The models: ${MODELS.join(", ")}.`);
        } else {
            options.names.push(arg);
        }
    }
    for (const name of ["epochs", "seeds", "threads"]) {
        if (options[name] !== null && !(Number.isInteger(options[name]) && options[name] >= 1)) {
            throw new Error(`--${name} must be a whole number of at least 1.`);
        }
    }
    return options;
}

// --- The models and their samples ------------------------------------------------------------------

// He-normal kernels drawn from a seed: seed 0 gives the default ones.
const kernelOf = (seed) => ({ "kernelInitializer": new gw.initializers.HeNormal({ seed }) });

// The classifier of 08-smaller-models.mjs: its data (from its generator's seed 8), its layers,
// its batches (not shuffled) and its optimizer. Its test samples are its validation samples.
function tutorial() {
    const [FEATURES, CLASSES] = [32, 4];
    const random = randomNumbers(8);
    const patterns = Array.from({ "length": CLASSES }, () => Array.from({ "length": FEATURES }, () => random() * 2 - 1));
    const draw = (count) => Array.from({ "length": count }, (_, index) => ({
        "x": Float32Array.from(patterns[index % CLASSES], (value) => value + (random() * 2 - 1) * 2),
        "label": index % CLASSES
    }));
    const [train, test] = [draw(1024), draw(512)];
    return {
        "shape": [FEATURES],
        "classes": CLASSES,
        "test": { "x": Float32Array.from(test.flatMap(({ x }) => Array.from(x))), "labels": Int32Array.from(test, ({ label }) => label), "count": test.length },
        trainingSet() {
            const dataset = new gw.data.Dataset(async (index) => ({
                "x": new gw.data.Tensor(train[index].x, [FEATURES]),
                "y": new gw.data.Tensor(Float32Array.from({ "length": CLASSES }, (_, k) => (k === train[index].label ? 1 : 0)), [CLASSES])
            }), { "batch": 32 });
            train.forEach((_, index) => dataset.add(index));
            return dataset;
        },
        build(resource, seed) {
            const input = new gw.layers.Input({ "shape": [FEATURES] });
            const hidden1 = new gw.layers.Dense({ "name": "hidden1", "units": 128, "activation": "relu", ...kernelOf(seed) }).connect(input);
            const hidden2 = new gw.layers.Dense({ "name": "hidden2", "units": 128, "activation": "relu", ...kernelOf(seed) }).connect(hidden1);
            const scores = new gw.layers.Dense({ "name": "scores", "units": CLASSES, ...kernelOf(seed) }).connect(hidden2);
            return gw.model.create({
                "inputs": [input],
                "outputs": [scores],
                "losses": [new gw.losses.SoftmaxCrossEntropy()],
                "optimizer": new gw.optimizers.Adam({ "learningRate": 0.003 }),
                "resources": [resource]
            });
        }
    };
}

// An image benchmark of workloads.mjs: its model as modelOf() (gradweaver.mjs) builds it, and
// its samples as samplesOf() makes them (pixels over maxValue), but all of them.
async function benchmarkOf(benchmark) {
    const data = await load(benchmark.dataset, { "download": false });
    const size = data.shape.reduce((a, b) => a * b, 1);
    const shape = benchmark.filters ? (data.shape.length === 2 ? [...data.shape, 1] : data.shape) : [size];
    const classes = data.classes.length;
    const pixels = (part, index) => Float32Array.from(part.images.subarray(index * size, (index + 1) * size), (value) => value / data.maxValue);
    const { test } = data;
    return {
        shape,
        classes,
        "test": { "x": Float32Array.from(test.images.subarray(0, test.count * size), (value) => value / data.maxValue), "labels": Int32Array.from(test.labels.subarray(0, test.count)), "count": test.count },
        trainingSet(seed) {
            const dataset = new gw.data.Dataset(async (index) => ({
                "x": new gw.data.Tensor(pixels(data.train, index), shape),
                "y": new gw.data.Tensor(Float32Array.from({ "length": classes }, (_, k) => (k === data.train.labels[index] ? 1 : 0)), [classes])
            }), { "batch": benchmark.batch, "shuffle": true, seed });
            for (let index = 0; index < data.train.count; index++) {
                dataset.add(index);
            }
            return dataset;
        },
        build(resource, seed) {
            const { layers } = gw;
            const input = new layers.Input({ shape });
            let last = input;
            for (const filters of benchmark.filters ?? []) {
                last = new layers.Conv2D({ filters, "kernelSize": 3, "padding": "same", "activation": "relu", ...kernelOf(seed) }).connect(last);
                last = new layers.MaxPooling2D().connect(last);
            }
            if (benchmark.filters) {
                last = new layers.Flatten().connect(last);
            }
            for (const units of benchmark.hidden) {
                last = new layers.Dense({ units, "activation": "relu", ...kernelOf(seed) }).connect(last);
            }
            return gw.model.create({
                "inputs": [input],
                "outputs": [new layers.Dense({ "units": classes, ...kernelOf(seed) }).connect(last)],
                "losses": [new gw.losses.SoftmaxCrossEntropy()],
                "optimizer": new gw.optimizers.Adam({ "learningRate": 0.001 }),
                "resources": [resource]
            });
        }
    };
}

// --- Measuring -----------------------------------------------------------------------------------

// The test samples' scores from a model, CHUNK samples at a time.
async function scoresOf(model, { shape, classes, test }) {
    const size = shape.reduce((a, b) => a * b, 1);
    const scores = new Float32Array(test.count * classes);
    for (let start = 0; start < test.count; start += CHUNK) {
        const count = Math.min(CHUNK, test.count - start);
        const batch = new gw.data.Tensor(test.x.slice(start * size, (start + count) * size), [count, ...shape]);
        const predicted = await model.predict(batch);
        scores.set(await predicted.data(), start * classes);
        batch.dispose();
        predicted.dispose();
    }
    return scores;
}

// { accuracy, loss (softmax cross-entropy, the mean), changed (samples whose class is not the
// one in `reference`), classes (of every sample: its highest score) }.
function resultOf(scores, { classes, test }, reference = null) {
    const result = { "accuracy": 0, "loss": 0, "changed": 0, "classes": new Int32Array(test.count) };
    for (let row = 0; row < test.count; row++) {
        const scoresOfRow = scores.subarray(row * classes, (row + 1) * classes);
        let best = 0;
        for (let k = 1; k < classes; k++) {
            best = scoresOfRow[k] > scoresOfRow[best] ? k : best;
        }
        const top = scoresOfRow[best];
        const sum = scoresOfRow.reduce((total, value) => total + Math.exp(value - top), 0);
        result.loss += Math.log(sum) + top - scoresOfRow[test.labels[row]];
        result.accuracy += best === test.labels[row] ? 1 : 0;
        result.changed += reference !== null && reference[row] !== best ? 1 : 0;
        result.classes[row] = best;
    }
    return { ...result, "accuracy": result.accuracy / test.count, "loss": result.loss / test.count };
}

async function bytesOf(model, options) {
    const chunks = [];
    await model.export((chunk) => chunks.push(chunk), options);
    const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
    let offset = 0;
    for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.length;
    }
    return bytes;
}

// --- Running -----------------------------------------------------------------------------------

const options = parseOptions(process.argv.slice(2));
const names = options.names.length > 0 ? options.names : Object.keys(EPOCHS);
const resource = await gw.backend.addResource({ "backend": options.backend, "options": { "threads": options.threads } });
console.log(`GradWeaver ${gw.version}, "${options.backend}" on ${options.threads} threads, Node ${process.version}\n`);

const percent = (value) => `${(value * 100).toFixed(2)}%`;
const cell = (each, changed = null) => `${percent(each.accuracy).padStart(7)} ${each.loss.toFixed(4)}${changed === null ? "" : ` ${String(changed).padStart(5)} changed`}`;
const results = [];
for (const name of names) {
    if (name !== "tutorial" && !(await isDownloaded(BENCHMARKS[name].dataset))) {
        console.log(`${name}: no dataset ${BENCHMARKS[name].dataset}; npm run dependency -- ${BENCHMARKS[name].dataset}\n`);
        continue;
    }
    const workload = name === "tutorial" ? tutorial() : await benchmarkOf(BENCHMARKS[name]);
    const epochs = options.epochs ?? EPOCHS[name] ?? 5;
    console.log(`${name}: ${epochs} epochs, ${workload.test.count} test samples (accuracy, loss, and the samples given another class)`);
    for (let seed = 0; seed < options.seeds; seed++) {
        const model = await workload.build(resource, seed);
        const start = performance.now();
        await model.fit(workload.trainingSet(seed), { epochs });
        const seconds = (performance.now() - start) / 1000;
        const float32 = resultOf(await scoresOf(model, workload), workload);
        const entry = { "model": name, seed, epochs, seconds, "bytes": { "float32": (await bytesOf(model)).length }, "float32": { "accuracy": float32.accuracy, "loss": float32.loss } };
        for (const dtype of DTYPES) {
            const bytes = await bytesOf(model, { "quantize": dtype });
            const loaded = await gw.model.load(bytes, { "resources": [resource] });
            const { accuracy, loss, changed } = resultOf(await scoresOf(loaded, workload), workload, float32.classes);
            await loaded.dispose();
            entry.bytes[dtype] = bytes.length;
            entry[dtype] = { accuracy, loss, changed };
        }
        await model.dispose();
        results.push(entry);
        console.log(`  seed ${seed} (${seconds.toFixed(0)} s)  float32 ${cell(entry.float32)}   int8 ${cell(entry.int8, entry.int8.changed)}   int4 ${cell(entry.int4, entry.int4.changed)}`);
    }
    const last = results.at(-1).bytes;
    console.log(`  files: ${last.float32} bytes in float32, ${last.int8} in int8, ${last.int4} in int4\n`);
}
await gw.backend.removeResource(resource);

if (options.json) {
    await writeFile(options.json, `${JSON.stringify({ "library": gw.version, "backend": options.backend, "threads": options.threads, "date": new Date().toISOString(), results }, null, 4)}\n`);
    console.log(`The results are in ${options.json}.`);
}
