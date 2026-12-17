// What training in rounds (distribution { mode: "replicas", syncEvery }) costs in accuracy: each
// benchmark trained for the same epochs on one resource, and on two in rounds (each trains whole
// batches alone, and the weights are averaged every `syncEvery` batches per resource), from the same
// starting weights, then measured on its test samples. Step 8 of the distribution plan has the
// numbers. Both resources are this process's CPU ("wasm"), so it measures the training, not speed.
//
//   node tests/bench/training/rounds-accuracy.mjs                       mnist, fashion-mnist, cifar10, california-housing
//   node tests/bench/training/rounds-accuracy.mjs mnist --epochs 5 --sync 4,16,64 --seeds 2
//
// It runs the built library (dist/). The datasets come from datasets/ (npm run dependency).

import gw from "gradweaver";
import { accuracySamples, trained } from "./accuracy.mjs";
import { BENCHMARKS, describeResult } from "../shared/workloads.mjs";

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

const options = parseOptions(process.argv.slice(2));
const resources = [await gw.backend.addResource({ "backend": "wasm" }), await gw.backend.addResource({ "backend": "wasm" })];
for (const name of options.names) {
    const benchmark = BENCHMARKS[name];
    const samples = await accuracySamples(benchmark);
    if (samples === null) {
        console.log(`${name}: skipped, its dataset is not downloaded (npm run dependency -- --datasets)`);
        continue;
    }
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
