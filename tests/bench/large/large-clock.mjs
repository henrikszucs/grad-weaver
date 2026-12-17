// The large networks' training step and prediction by the clock on "cuda" and "vulkan", as the plans
// compare them with PyTorch's (docs/plans/done/2026-12-17-rest-of-the-gap.md): a step as one fit() of
// many batches, the next loaded while one runs (the steps overlap, as a training run's do), its
// warm-up 8 s first, past NVIDIA's Vulkan driver's stall a few seconds into a process (repeat a
// run that caught it: several times slower); a prediction of a batch, its input and outputs on the
// device, waited for each time. With --kernels, a step's dispatches by kernel: how many, how many
// under 5 µs and their GPU time (the device's timing: "cuda"'s events overstate small kernels,
// "vulkan"'s timestamps do not). The model's compile.precision is --precision's (bfloat16 by
// default; none for float32). PyTorch's side is large_reference.py --precision bf16 --guide.
//
//   node tests/bench/large/large-clock.mjs                              both networks, both backends
//   node tests/bench/large/large-clock.mjs resnet50 --backends cuda
//   --batches 40 (the step's fit), --runs 2 (fits timed, the least), --predict (predictions only),
//   --precision bfloat16|float16|none, --kernels (a step's dispatches by kernel)
//
// It runs the sources (src/), in Node 26.9 or later.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { NETWORKS } from "./large-networks.mjs";

function parse(argv) {
    const options = { "names": [], "backends": ["cuda", "vulkan"], "batches": 40, "runs": 2, "predict": false, "precision": "bfloat16", "kernels": false };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (arg === "--backends") {
            options.backends = argv[++index].split(",");
        } else if (arg === "--batches" || arg === "--runs") {
            options[arg.slice(2)] = Number(argv[++index]);
        } else if (arg === "--precision") {
            options.precision = argv[++index];
        } else if (arg === "--predict" || arg === "--kernels") {
            options[arg.slice(2)] = true;
        } else if (NETWORKS[arg]) {
            options.names.push(arg);
        } else {
            throw new Error(`Unknown option or network ${arg}. See the comment at the top of this file.`);
        }
    }
    options.names = options.names.length > 0 ? options.names : Object.keys(NETWORKS);
    return options;
}

// The ms of one fit() step over `batches` batches, the least of `runs`, after an 8 s warm-up.
async function stepTime(model, network, { batches, runs }) {
    const datasetOf = (count) => {
        const dataset = new gw.data.Dataset(async () => network.sample(), { "batch": network.batch });
        dataset.add(...Array.from({ "length": count * network.batch }, (_, index) => index));
        return dataset;
    };
    const warm = datasetOf(8);
    for (const start = performance.now(); performance.now() - start < 8000;) {
        await model.fit(warm, { "epochs": 1 });
    }
    const dataset = datasetOf(batches);
    const times = [];
    for (let run = 0; run < runs; run++) {
        const start = performance.now();
        await model.fit(dataset, { "epochs": 1 });
        times.push((performance.now() - start) / batches);
    }
    return Math.min(...times);
}

// The ms of a prediction of a batch, its input on the device and its outputs left there, each
// waited for (a read of 4 bytes after it), the least of three runs of 20, after a 5 s warm-up.
async function predictionTime(model, network, resource) {
    const sample = network.sample();
    const shape = [network.batch, ...sample.x.shape];
    const host = new gw.data.Tensor(new (sample.x.dtype === "int32" ? Int32Array : Float32Array)(shape.reduce((a, b) => a * b, 1)), shape, { "dtype": sample.x.dtype });
    const input = await host.to(resource);
    host.dispose();
    const { device } = getResource(resource);
    const probe = device.allocate(device.byteLength("float32", 1));
    const once = async () => {
        (await model.predict(input)).dispose();
        const read = device.read(probe, "float32", 1);
        await device.submit();
        await read;
    };
    for (const start = performance.now(); performance.now() - start < 5000;) {
        await once();
    }
    const times = [];
    for (let round = 0; round < 3; round++) {
        const start = performance.now();
        for (let k = 0; k < 20; k++) {
            await once();
        }
        times.push((performance.now() - start) / 20);
    }
    device.free(probe);
    input.dispose();
    return Math.min(...times);
}

// A step's dispatches by kernel: [kernel, count, under 5 µs, GPU ms], the most first.
async function kernelsOf(model, network, dispatches) {
    const dataset = new gw.data.Dataset(async () => network.sample(), { "batch": network.batch });
    dataset.add(...Array.from({ "length": network.batch }, (_, index) => index));
    for (let k = 0; k < 4; k++) {
        await model.fit(dataset, { "epochs": 1 });
    }
    dispatches.length = 0;
    await model.fit(dataset, { "epochs": 1 });
    const by = new Map();
    for (const { label, ms } of dispatches) {
        const row = by.get(label?.kernel ?? "(no label)") ?? [0, 0, 0];
        by.set(label?.kernel ?? "(no label)", [row[0] + 1, row[1] + (ms < 0.005 ? 1 : 0), row[2] + ms]);
    }
    return [...by].map(([kernel, row]) => [kernel, ...row]).sort((a, b) => b[1] - a[1]);
}

const options = parse(process.argv.slice(2));
for (const name of options.names) {
    for (const backend of options.backends) {
        const network = NETWORKS[name];
        let resource;
        try {
            resource = await gw.backend.addResource({ backend });
        } catch (error) {
            console.log(`${name} on "${backend}": passed over (${error.message.split("\n")[0]})`);
            continue;
        }
        const dispatches = [];
        if (options.kernels) {
            // Before the model, so that its plans label their dispatches.
            getResource(resource).device.timing = { "record": (label, ms) => dispatches.push({ label, ms }) };
        }
        const model = await network.create(resource, options.precision === "none" ? undefined : { "precision": options.precision });
        const parts = [];
        if (options.kernels) {
            const kernels = await kernelsOf(model, network, dispatches);
            const total = kernels.reduce((sum, row) => sum + row[1], 0);
            console.log(`${name} on "${backend}" (${options.precision}): a step's ${total} dispatches, ${kernels.reduce((sum, row) => sum + row[2], 0)} under 5 us, ${kernels.reduce((sum, row) => sum + row[3], 0).toFixed(1)} ms of GPU`);
            kernels.forEach(([kernel, count, small, ms]) => console.log(`  ${String(count).padStart(5)} ${String(small).padStart(5)} small ${ms.toFixed(2).padStart(7)} ms  ${kernel}`));
        } else {
            if (!options.predict) {
                parts.push(`a training step ${(await stepTime(model, network, options)).toFixed(2)} ms`);
            }
            parts.push(`a prediction ${(await predictionTime(model, network, resource)).toFixed(2)} ms`);
            console.log(`${name} on "${backend}" (${options.precision}, batch ${network.batch}): ${parts.join(", ")}`);
        }
        await model.dispose();
        await gw.backend.removeResource(resource);
    }
}
process.exit(0);
