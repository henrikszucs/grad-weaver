// What smaller gradients (distribution { mode: "replicas", gradientDType }) cost in accuracy: each
// benchmark trained for the same epochs on one resource, and on two replicas whose gradients are
// rounded to each dtype (with error feedback) before they are averaged, from the same starting
// weights, then measured on its test samples. Step 17 of the distribution plan has the numbers.
// Both resources are this process's CPU ("wasm"), so it measures the training, not speed.
//
//   node tests/bench/training/gradient-accuracy.mjs                     mnist, fashion-mnist, cifar10, california-housing
//   node tests/bench/training/gradient-accuracy.mjs mnist --epochs 5 --dtypes float16,fp8_e5m2 --seeds 2
//
// It runs the built library (dist/). The datasets come from datasets/ (npm run dependency).

import gw from "gradweaver";
import { accuracySamples, trained } from "./accuracy.mjs";
import { BENCHMARKS, describeResult } from "../shared/workloads.mjs";

function parseOptions(args) {
    const options = { "names": [], "epochs": 3, "dtypes": ["float32", "float16", "bfloat16", "fp8_e4m3"], "seeds": 1 };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--epochs" || arg === "--seeds") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--dtypes") {
            options.dtypes = args[++index].split(",");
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
        const start = (await trained(benchmark, samples, [resources[0]], undefined, 0, null, seed)).weights;
        const one = await trained(benchmark, samples, [resources[0]], undefined, options.epochs, start, seed);
        const line = [`${name.padEnd(20)} seed ${seed}  one resource: ${describeResult(one.result)}`];
        for (const dtype of options.dtypes) {
            // float32: replicas as they are, the gradients not rounded.
            const distribution = dtype === "float32" ? { "mode": "replicas" } : { "mode": "replicas", "gradientDType": dtype };
            const replicas = await trained(benchmark, samples, resources, distribution, options.epochs, start, seed);
            line.push(`${dtype}: ${describeResult(replicas.result)}`);
        }
        Object.values(start).forEach((tensor) => tensor.dispose());
        console.log(line.join("  "));
    }
}
await Promise.all(resources.map((id) => gw.backend.removeResource(id)));
