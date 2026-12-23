// A training step (or a prediction) of the zoo's networks on "webgpu" beside the same on "vulkan",
// kernel by kernel (docs/plans/done/2026-12-22-webgpu-speed.md, step 1). Both run the same WGSL, so a
// kernel that takes longer on one, or that one has and the other lacks, says where "webgpu" loses
// on the GPU; and each backend's time by the clock beside its GPU's says what is the host's. The
// clock: timing.mjs's stepTime() or predictionTime() on a resource of the backend's own device,
// untimed. The kernels: a second model, on a device that times each dispatch ("webgpu": a device
// made with "timestamp-query", a pass a dispatch, ../shared/webgpu-timing.mjs, Dawn's timestamps
// not rounded to 65.5 µs; "vulkan": its own timestamps), its dispatches of one step (or
// prediction) after a few, by kernel, the backend's name taken off.
//
//   node tests/bench/zoo/zoo-beside.mjs lstm gcn         these networks (default: all)
//   --predict (a prediction of the batch instead of a training step), --precision bfloat16
//   (default float32), --top 16 (the rows shown), --batches 10 --runs 2 (the clock's)
//
// It runs the sources (src/), in Node 26.9 or later (for "vulkan").

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { findGPU } from "../../../src/backend/webgpu/adapters.js";
import { timedDevice, WebGpuTiming } from "../shared/webgpu-timing.mjs";
import { NETWORKS } from "./networks.mjs";
import { predictionTime, stepTime } from "./timing.mjs";

function parse(argv) {
    const options = { "names": [], "predict": false, "precision": "float32", "top": 16, "batches": 10, "runs": 2 };
    for (let index = 0; index < argv.length; index++) {
        const arg = argv[index];
        if (arg === "--predict") {
            options.predict = true;
        } else if (arg === "--precision") {
            options.precision = argv[++index];
        } else if (["--top", "--batches", "--runs"].includes(arg)) {
            options[arg.slice(2)] = Number(argv[++index]);
        } else if (Object.hasOwn(NETWORKS, arg)) {
            options.names.push(arg);
        } else {
            throw new Error(`Unknown option or network ${arg} (the networks: ${Object.keys(NETWORKS).join(", ")}). See the comment at the top of this file.`);
        }
    }
    options.names = options.names.length > 0 ? options.names : Object.keys(NETWORKS);
    return options;
}

// A dataset of `count` batches of `network`'s made-up samples.
function batchesOf(network, count) {
    const sample = network.sample(gw);
    const dataset = new gw.data.Dataset(async (index) => sample(index), { "batch": network.batch });
    dataset.add(...Array.from({ "length": count * network.batch }, (_, index) => index));
    return dataset;
}

// `network`'s inputs for a batch of `batch` made-up samples: a tensor of each input, the samples'
// one after another (as timing.mjs's predictionTime() makes them).
async function batchInputs(network, batch) {
    const samples = Array.from({ "length": batch }, (_, index) => network.sample(gw)(index));
    const inputs = [];
    for (let input = 0; input < [samples[0].x].flat().length; input++) {
        const parts = samples.map(({ x }) => [x].flat()[input]);
        const values = await Promise.all(parts.map((part) => part.data()));
        const joined = new values[0].constructor(values.reduce((size, each) => size + each.length, 0));
        values.reduce((at, each) => (joined.set(each, at), at + each.length), 0);
        inputs.push(new gw.data.Tensor(joined, [batch, ...parts[0].shape], { "dtype": parts[0].dtype }));
    }
    samples.forEach(({ x, y }) => [x, y].flat().forEach((tensor) => tensor.dispose()));
    return inputs;
}

const compileOf = (options) => (options.precision === "float32" ? undefined : { "precision": options.precision });

// The ms of a step (or a prediction) by the clock, on a resource of `backend`'s own device.
async function clockOf(backend, network, options) {
    const resource = await gw.backend.addResource({ backend });
    try {
        const model = await network.create(gw, { "resources": [resource], "compile": compileOf(options) });
        try {
            return options.predict ? await predictionTime(model, network, network.batch, resource, backend)
                : await stepTime(model, network, network.batch, { "batches": options.batches, "runs": options.runs, "warmUp": 3000 });
        } finally {
            await model.dispose();
        }
    } finally {
        await gw.backend.removeResource(resource);
    }
}

// A timed resource of `backend`: { resource, dispatches(), close() }.
async function timedResource(backend) {
    if (backend === "webgpu") {
        // Dawn rounds timestamps down to 2^16 ns (65.5 µs) unless told not to.
        const gpu = await findGPU(["disable-dawn-features=timestamp_quantization"]);
        const device = await timedDevice(gpu);
        const resource = await gw.backend.addResource({ "backend": "webgpu", device });
        const timing = new WebGpuTiming(device);
        getResource(resource).device.timing = timing;
        const close = async () => {
            await gw.backend.removeResource(resource);
            timing.destroy();
            device.destroy();
        };
        return { resource, "dispatches": () => timing.dispatches(), close };
    }
    const resource = await gw.backend.addResource({ backend });
    let recorded = [];
    getResource(resource).device.timing = { "record": (label, ms) => recorded.push({ label, ms }) };
    const dispatches = async () => {
        const result = recorded;
        recorded = [];
        return result;
    };
    return { resource, dispatches, "close": () => gw.backend.removeResource(resource) };
}

// One step's (or prediction's) dispatches on `backend`, by kernel: Map(kernel -> { count, ms }).
async function kernelsOf(backend, network, options) {
    const { resource, dispatches, close } = await timedResource(backend);
    try {
        const model = await network.create(gw, { "resources": [resource], "compile": compileOf(options) });
        const x = options.predict ? await batchInputs(network, network.batch) : null;
        try {
            const dataset = batchesOf(network, 1);
            const once = async () => {
                if (options.predict) {
                    const outputs = [await model.predict(x.length === 1 ? x[0] : x)].flat();
                    await outputs[0].data();
                    outputs.forEach((tensor) => tensor.dispose());
                } else {
                    await model.fit(dataset, { "epochs": 1 });
                }
            };
            for (let k = 0; k < 4; k++) {
                await once();
            }
            await dispatches();
            await once();
            const by = new Map();
            for (const { label, ms } of await dispatches()) {
                const kernel = String(label?.kernel ?? "(no label)").replace(/^(webgpu|vulkan)\./, "");
                const row = by.get(kernel) ?? { "count": 0, "ms": 0 };
                row.count += 1;
                row.ms += ms;
                by.set(kernel, row);
            }
            return by;
        } finally {
            x?.forEach((tensor) => tensor.dispose());
            await model.dispose();
        }
    } finally {
        await close();
    }
}

const sum = (rows, key) => [...rows.values()].reduce((total, row) => total + row[key], 0);
const cell = (row) => (row ? `${row.ms.toFixed(3).padStart(9)} ${String(row.count).padStart(5)}` : `${"-".padStart(9)} ${"".padStart(5)}`);

const options = parse(process.argv.slice(2));
const backends = ["webgpu", "vulkan"];
for (const backend of backends) {
    if (!(await gw.backend.isAvailable(backend))) {
        throw new Error(`"${backend}" is not available here; this tool compares the two.`);
    }
}
for (const name of options.names) {
    const network = NETWORKS[name];
    const what = options.predict ? `a prediction of ${network.batch}` : `a training step of ${network.batch}`;
    const results = {};
    for (const backend of backends) {
        results[backend] = { "clock": await clockOf(backend, network, options), "kernels": await kernelsOf(backend, network, options) };
    }
    const [web, vk] = backends.map((backend) => results[backend]);
    console.log(`\n${name}, ${options.precision}, ${what}: by the clock "webgpu" ${web.clock.toFixed(3)} ms, "vulkan" ${vk.clock.toFixed(3)} ms (${(web.clock / vk.clock).toFixed(2)} times)`);
    console.log(`  GPU: "webgpu" ${sum(web.kernels, "ms").toFixed(3)} ms in ${sum(web.kernels, "count")} dispatches, "vulkan" ${sum(vk.kernels, "ms").toFixed(3)} ms in ${sum(vk.kernels, "count")}`);
    console.log(`  ${"webgpu ms".padStart(9)} ${"count".padStart(5)}  ${"vulkan ms".padStart(9)} ${"count".padStart(5)}  kernel`);
    const kernels = [...new Set([...web.kernels.keys(), ...vk.kernels.keys()])];
    const largest = (kernel) => Math.max(web.kernels.get(kernel)?.ms ?? 0, vk.kernels.get(kernel)?.ms ?? 0);
    kernels.sort((a, b) => largest(b) - largest(a));
    for (const kernel of kernels.slice(0, options.top)) {
        console.log(`  ${cell(web.kernels.get(kernel))}  ${cell(vk.kernels.get(kernel))}  ${kernel}`);
    }
}
