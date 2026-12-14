// What training in rounds (distribution { mode: "replicas", syncEvery }) costs in accuracy: each
// benchmark trained for the same epochs on one resource, and on two in rounds (each trains whole
// batches alone, and the weights are averaged every `syncEvery` batches per resource), from the same
// starting weights, then measured on its test samples. Step 8 of the distribution plan has the
// numbers. Both resources are this process's CPU ("wasm"), so it measures the training, not speed.
//
//   node tests/bench/rounds-accuracy.mjs                       mnist, fashion-mnist, cifar10, california-housing
//   node tests/bench/rounds-accuracy.mjs mnist --epochs 5 --sync 4,16,64 --seeds 2
//
// It runs the built library (dist/). The datasets come from datasets/ (npm run dependency).

import gw from "gradweaver";
import { isDownloaded } from "../../datasets/index.mjs";
import { modelOf } from "./gradweaver.mjs";
import { BENCHMARKS, describeResult, resultOf, samplesOf } from "./workloads.mjs";

function parseOptions(args) {
    const options = { "names": [], "epochs": 3, "sync": [8, 32], "seeds": 1 };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--epochs" || arg === "--seeds") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--sync") {
            options.sync = args[++index].split(",").map(Number);
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else {
            options.names.push(arg);
        }
    }
    options.names = options.names.length > 0 ? options.names : ["mnist", "fashion-mnist", "cifar10", "california-housing"];
    return options;
}

// Trains a benchmark's model on `resources` for `epochs`, from the weights `start`, and measures it.
async function trained(benchmark, samples, resources, distribution, epochs, start, seed) {
    const model = await modelOf(gw, benchmark, samples, resources, undefined, undefined, distribution ? { distribution } : {});
    try {
        if (start) {
            // Each model numbers its layers anew: the weights are given in their order.
            const own = await model.getWeights();
            const names = Object.keys(own);
            Object.values(own).forEach((tensor) => tensor.dispose());
            await model.setWeights(Object.fromEntries(Object.values(start).map((tensor, index) => [names[index], tensor])));
        }
        const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, samples.shape), "y": new gw.data.Tensor(y, [samples.outputs]) }), { "batch": benchmark.batch, "shuffle": true, seed });
        dataset.add(...samples.train(samples.trainCount));
        const begun = performance.now();
        if (epochs > 0) {
            await model.fit(dataset, { epochs });
        }
        const seconds = (performance.now() - begun) / 1000;
        const size = samples.shape.reduce((a, b) => a * b, 1);
        const values = new Float32Array(samples.test.length * size);
        samples.test.forEach(({ x }, index) => values.set(x, index * size));
        const batch = new gw.data.Tensor(values, [samples.test.length, ...samples.shape]);
        const predicted = await model.predict(batch);
        const result = resultOf(samples, await predicted.data());
        [batch, predicted].forEach((tensor) => tensor.dispose());
        return { result, seconds, "weights": start ? null : await model.getWeights() };
    } finally {
        await model.dispose();
    }
}

const options = parseOptions(process.argv.slice(2));
const resources = [await gw.backend.addResource({ "backend": "wasm" }), await gw.backend.addResource({ "backend": "wasm" })];
for (const name of options.names) {
    const benchmark = BENCHMARKS[name];
    if (!(await isDownloaded(benchmark.dataset))) {
        console.log(`${name}: skipped, its dataset is not downloaded (npm run dependency -- --datasets)`);
        continue;
    }
    const samples = await samplesOf(benchmark);
    const data = await import("../../datasets/index.mjs").then(({ load }) => load(benchmark.dataset, { "download": false }));
    samples.trainCount = data.train?.count ?? data.rows.filter((_, index) => index % 5 !== 0).length;
    for (let seed = 0; seed < options.seeds; seed++) {
        // The starting weights: those of a model made once, given to every run.
        const fresh = await trained(benchmark, samples, [resources[0]], undefined, 0, null, seed);
        const start = fresh.weights;
        const one = await trained(benchmark, samples, [resources[0]], undefined, options.epochs, start, seed);
        const line = [`${name.padEnd(20)} seed ${seed}  one resource: ${describeResult(one.result)}`];
        for (const syncEvery of options.sync) {
            const rounds = await trained(benchmark, samples, resources, { "mode": "replicas", syncEvery }, options.epochs, start, seed);
            line.push(`rounds of ${syncEvery}: ${describeResult(rounds.result)}`);
        }
        Object.values(start).forEach((tensor) => tensor.dispose());
        console.log(line.join("  "));
    }
}
await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
