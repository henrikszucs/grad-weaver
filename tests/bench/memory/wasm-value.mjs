// The "wasm" backend with one value larger than a WebAssembly memory (4 GiB): such a value has a
// buffer of its own outside the device's memories (src/backend/wasm/outside.js), and the kernels
// that read or write it are computed in JavaScript (the "js" kernels, bit for bit the same), the
// others in WebAssembly as ever. A made-up network whose first Dense layer has a kernel of
// `--inputs` x 16,384 float32 weights (70,000 inputs: 4.6 GB) predicts a batch of 2 and trains a
// step with SGD, on "wasm" and, for comparison, on "js": how long each takes, what the resource
// holds, how many kernels ran in JavaScript for want of one memory, and the results, which must
// be the same on both and for any number of threads.
//
//   node tests/bench/memory/wasm-value.mjs                    "wasm" and "js", 8 threads
//   node tests/bench/memory/wasm-value.mjs --backends wasm    these backends (comma-separated)
//   node tests/bench/memory/wasm-value.mjs --threads 1        threads of the resource (default 8)
//   node tests/bench/memory/wasm-value.mjs --inputs 70000     the layer's inputs (default 70,000; 65,000
//                                                      and fewer fit a memory: all WebAssembly)
//   node tests/bench/memory/wasm-value.mjs --runs 3           predictions and steps timed (default 3)
//
// A run holds about twice the weight (the weight and its gradient) and, on "js" with threads, a
// third copy that the pool makes for its workers: it asks for three times the weight of free
// memory first, and passes over a backend otherwise. It uses the sources (src/).

import os from "node:os";
import gw from "../../../src/index.js";
import { MOVED } from "../../../src/backend/wasm/together.js";

const L = gw.layers;
const UNITS = 16384;

function parse(argv) {
    const options = { "backends": "wasm,js", "threads": 8, "inputs": 70000, "runs": 3 };
    for (let index = 0; index < argv.length; index += 2) {
        const name = argv[index].replace(/^--/, "");
        if (!(name in options) || argv[index + 1] === undefined) {
            throw new Error(`Unknown option ${argv[index]}. See the comment at the top of this file.`);
        }
        options[name] = name === "backends" ? argv[index + 1] : Number(argv[index + 1]);
    }
    return options;
}

async function timed(run) {
    const start = performance.now();
    await run();
    return performance.now() - start;
}

const median = (times) => [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)];
const megabytes = (bytes) => `${(bytes / 2 ** 20).toFixed(0)} MB`;
const seconds = (milliseconds) => `${(milliseconds / 1000).toFixed(2)} s`;

function model(resource, inputs) {
    const input = new L.Input({ "shape": [inputs] });
    const hidden = new L.Dense({ "units": UNITS, "activation": "relu", "kernelInitializer": new gw.initializers.Constant({ "value": 1 / UNITS }) }).connect(input);
    const output = new L.Dense({ "units": 4, "kernelInitializer": new gw.initializers.Constant({ "value": 1 / 128 }) }).connect(hidden);
    return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.01 }), "resources": [resource] });
}

const sample = (inputs, index) => ({
    "x": new gw.data.Tensor(Float32Array.from({ "length": inputs }, (_, k) => Math.sin(index + k)), [inputs]),
    "y": new gw.data.Tensor([1, 0, -1, 2].map((value) => value + index), [4])
});

async function measure(backend, options) {
    const { inputs, threads, runs } = options;
    const weight = inputs * UNITS * 4;
    console.log(`"${backend}", ${threads} thread${threads === 1 ? "" : "s"}: a Dense kernel of ${inputs} x ${UNITS} (${megabytes(weight)}), batch 2:`);
    if (os.freemem() < 3 * weight) {
        console.log(`  passed over: ${megabytes(os.freemem())} of memory are free, and the run asks for ${megabytes(3 * weight)}`);
        return null;
    }
    const resource = await gw.backend.addResource({ backend, "options": { threads } });
    try {
        const trained = await model(resource, inputs);
        const batch = new gw.data.Tensor(Float32Array.from({ "length": 2 * inputs }, (_, index) => Math.sin(index)), [2, inputs]);
        const results = [];
        const predict = async () => {
            const scores = await trained.predict(batch);
            results.push(Array.from(await scores.data()).join(" "));
            scores.dispose();
        };
        const before = MOVED.apart;
        const first = await timed(predict);
        const predictions = [];
        for (let run = 0; run < runs; run++) {
            predictions.push(await timed(predict));
        }
        const dataset = new gw.data.Dataset(async (index) => sample(inputs, index), { "batch": 2 });
        dataset.add(0, 1);
        const steps = [];
        const losses = [];
        for (let run = 0; run < runs; run++) {
            steps.push(await timed(async () => losses.push((await trained.fit(dataset, { "epochs": 1 }))[0].losses.train[0])));
        }
        await predict();
        console.log(`  predicting: first ${seconds(first)} (the weights are made), then ${seconds(median(predictions))}; a training step ${seconds(median(steps))}`);
        console.log(`  the resource holds ${megabytes(gw.memory().bytes[resource])}; kernels computed in JavaScript for want of one memory: ${MOVED.apart - before}`);
        console.log(`  losses ${losses.join(", ")}; scores after: ${results.at(-1)}`);
        batch.dispose();
        dataset.dispose();
        await trained.dispose();
        return [results[0], results.at(-1), ...losses].join("; ");
    } catch (error) {
        console.log(`  failed: ${error.message.slice(0, 600)}${error.cause ? ` (${error.cause.message})` : ""}`);
        return null;
    } finally {
        await gw.backend.removeResource(resource);
    }
}

const options = parse(process.argv.slice(2));
const outcomes = [];
for (const backend of options.backends.split(",")) {
    outcomes.push(await measure(backend, options));
}
const made = outcomes.filter((outcome) => outcome !== null);
if (made.length > 1) {
    console.log(made.every((outcome) => outcome === made[0]) ? "The backends' results are the same, bit for bit." : "THE BACKENDS' RESULTS DIFFER.");
}
// The pools' workers are not waited for.
process.exit(0);
