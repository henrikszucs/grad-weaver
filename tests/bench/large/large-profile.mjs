// Where the large networks' time goes on a GPU backend (step 1 of
// docs/plans/done/2026-12-16-faster-than-pytorch.md): a training step, an evaluation and a prediction of
// the networks of large-networks.mjs on "vulkan" or "cuda", each dispatch timed by the device (its
// timestamps), summed by kind of work and by kernel. Each kind's work is counted from the model's
// graph: the multiply-adds of products, convolutions and attention, the bytes the other ops read
// and write; so its TFLOPS or GB/s say how far it is from the GPU's peak (--tflops, --bandwidth;
// the defaults are the RTX 3090's float32 and memory). The counts are of the graph's ops before
// rewrites and fusion: the bytes of normalization and reductions are an upper bound, and those
// of element-wise work, which fusion keeps out of memory, are not given. PyTorch's side is
// large_reference.py --profile.
//
//   node tests/bench/large/large-profile.mjs                          both networks on "vulkan"
//   node tests/bench/large/large-profile.mjs gpt2 --backend cuda      one network, another backend
//   node tests/bench/large/large-profile.mjs --precision bfloat16     compile.precision of the models
//   --runs 3 (of each, timed), --top 12 (kernels listed), --tflops 35.6, --bandwidth 936
//
// It runs the sources (src/).

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { getDType } from "../../../src/core/dtype/index.js";
import { resolveShape, sizeOf } from "../../../src/core/graph/shape.js";
import { neededNodes } from "../../../src/core/runtime/step.js";
import { INTERNALS } from "../../../src/model/model.js";
import { NETWORKS } from "./large-networks.mjs";

function parseOptions(args) {
    const options = { "names": [], "backend": "vulkan", "precision": null, "runs": 3, "top": 12, "tflops": 35.6, "bandwidth": 936 };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--backend" || arg === "--precision") {
            options[arg.slice(2)] = args[++index];
        } else if (["--runs", "--top", "--tflops", "--bandwidth"].includes(arg)) {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else if (NETWORKS[arg]) {
            options.names.push(arg);
        } else {
            throw new Error(`There is no network "${arg}": ${Object.keys(NETWORKS).join(", ")}.`);
        }
    }
    if (!["vulkan", "cuda"].includes(options.backend)) {
        throw new Error("--backend is \"vulkan\" or \"cuda\", whose devices time their dispatches.");
    }
    options.names = options.names.length > 0 ? options.names : Object.keys(NETWORKS);
    return options;
}

// The kinds of work, by an op's name (of the graph, or of a step of the plan: "fused(...)" is
// element-wise work). Products, convolutions and attention compute; the others move memory.
const PRODUCTS = new Set(["matmul", "dense", "matmulTransposed", "quantizedMatmul", "dequantizedMatmul", "dequantizedDense"]);
const NORMALIZATION = new Set(["normalize", "normalizeGrad", "variance"]);
const FREE = new Set(["reshape", "read", "assign", "input", "constant", "stopGradient", "dim"]);
function kindOf(op) {
    if (PRODUCTS.has(op)) {
        return "products";
    }
    if (op.startsWith("conv")) {
        return "convolutions";
    }
    if (op.startsWith("attention")) {
        return "attention";
    }
    if (NORMALIZATION.has(op)) {
        return "normalization";
    }
    return op.startsWith("reduce") || op === "logSoftmax" || op === "softmax" ? "reductions" : "element-wise and copies";
}

// A node's work, for a batch: { multiplyAdds } of what computes, { bytes } of the rest.
function workOf(node, batch) {
    const shapes = node.inputs.map((input) => resolveShape(input.shape, batch));
    const [output] = node.outputs.map((value) => resolveShape(value.shape, batch));
    const kind = kindOf(node.op);
    if (kind === "products") {
        const axis = node.op === "matmulTransposed" && node.attrs.axesA ? node.attrs.axesA.at(-1) : shapes[0].length - 1;
        return { "multiplyAdds": sizeOf(output) * shapes[0][axis] };
    }
    if (kind === "convolutions") {
        // Each output position of the forward convolution meets the kernel of its channel once:
        // the output of a convolution, the first input (the output's gradient) of a transposed one,
        // the second of a kernel gradient, whose result is the kernel.
        const kernelSize = sizeOf(shapes[1]);
        if (node.op.endsWith("KernelGradient")) {
            return { "multiplyAdds": kernelSize * sizeOf(output) / output.at(-1) };
        }
        return { "multiplyAdds": sizeOf(node.op.includes("Transpose") ? shapes[0] : output) * kernelSize / shapes[1].at(-1) };
    }
    if (kind === "attention") {
        // [batch, steps, heads, size]: each query step with each key position, twice forward (the
        // scores, the weighted values), five times backward; half of it under a causal mask.
        const pairs = sizeOf(shapes[0]) * shapes[1][1] * (node.attrs.causal ? 0.5 : 1);
        return { "multiplyAdds": pairs * (node.op.includes("Grad") ? 5 : 2) };
    }
    if (FREE.has(node.op)) {
        return { "bytes": 0 };
    }
    const bytes = (shape, dtype) => sizeOf(shape) * getDType(dtype).array.BYTES_PER_ELEMENT;
    return { "bytes": node.inputs.reduce((sum, input, index) => sum + bytes(shapes[index], input.dtype), 0) + node.outputs.reduce((sum, value) => sum + bytes(resolveShape(value.shape, batch), value.dtype), 0) };
}

// The work of a step ({ fetches, assigns }) of a model's graph by kind: kind -> { multiplyAdds, bytes }.
function stepWork(step, batch) {
    const work = {};
    for (const node of neededNodes(step.fetches ?? [], step.assigns ?? [])) {
        const counted = workOf(node, batch);
        const row = work[kindOf(node.op)] ??= { "multiplyAdds": 0, "bytes": 0 };
        row.multiplyAdds += counted.multiplyAdds ?? 0;
        row.bytes += counted.bytes ?? 0;
    }
    return work;
}

// The kind of a step of the plan, from its description (the timing's label): a product finished
// by the work after it (src/core/compiler/epilogues.js), "fused(matmul, ...)", is a product's.
const finishedProduct = (op) => [...PRODUCTS].some((product) => op.startsWith(`fused(${product},`));
// A reduction of the work before it (src/core/compiler/prologues.js), "fused(..., reduceSum)", is a reduction's.
const fusedReduction = (op) => /, reduce\w+\)$/.test(op);
const kindOfLabel = (label) => (finishedProduct(label.op) ? "products" : fusedReduction(label.op) ? "reductions" : label.op.startsWith("fused(") ? "element-wise and copies" : kindOf(label.op));

function report(title, dispatches, runs, work, options) {
    const total = dispatches.reduce((sum, { ms }) => sum + ms, 0) / runs;
    console.log(`\n  ${title}: GPU ${total.toFixed(1)} ms over ${Math.round(dispatches.length / runs)} dispatches`);
    const byKind = new Map();
    for (const { label, ms } of dispatches) {
        byKind.set(kindOfLabel(label), (byKind.get(kindOfLabel(label)) ?? 0) + ms / runs);
    }
    console.log(`  ${"ms".padStart(8)} ${"share".padStart(6)}  ${"kind".padEnd(24)} rate`);
    for (const [kind, ms] of [...byKind.entries()].sort((a, b) => b[1] - a[1])) {
        const counted = work[kind] ?? { "multiplyAdds": 0, "bytes": 0 };
        const rate = counted.multiplyAdds > 0
            ? `${(2 * counted.multiplyAdds / ms / 1e9).toFixed(1)} TFLOPS (${(200 * counted.multiplyAdds / ms / 1e9 / options.tflops).toFixed(0)}% of ${options.tflops})`
            : counted.bytes > 0 && kind !== "element-wise and copies" ? `at most ${(counted.bytes / ms / 1e6).toFixed(0)} GB/s (${(100 * counted.bytes / ms / 1e6 / options.bandwidth).toFixed(0)}% of ${options.bandwidth})` : "";
        console.log(`  ${ms.toFixed(2).padStart(8)} ${`${(100 * ms / total).toFixed(1)}%`.padStart(6)}  ${kind.padEnd(24)} ${rate}`);
    }
    const byKernel = new Map();
    for (const { label, ms } of dispatches) {
        const key = `${label.kernel} (${label.op.startsWith("fused(") ? "fused" : label.op})`;
        byKernel.set(key, (byKernel.get(key) ?? 0) + ms / runs);
    }
    console.log("  kernels:");
    for (const [kernel, ms] of [...byKernel.entries()].sort((a, b) => b[1] - a[1]).slice(0, options.top)) {
        console.log(`  ${ms.toFixed(2).padStart(8)} ${`${(100 * ms / total).toFixed(1)}%`.padStart(6)}  ${kernel}`);
    }
}

async function profile(name, options) {
    const network = NETWORKS[name];
    const resource = await gw.backend.addResource({ "backend": options.backend });
    const dispatches = [];
    const { device } = getResource(resource);
    device.timing = { "record": (label, ms) => dispatches.push({ label, ms }) };
    // Waits for the work sent so far: a read of 4 bytes resolves once it has run (a prediction
    // whose outputs stay on the device waits for nothing).
    const probe = device.allocate(device.byteLength("float32", 1));
    const settle = async () => {
        const read = device.read(probe, "float32", 1);
        await device.submit();
        await read;
    };
    const model = await network.create(resource, options.precision ? { "precision": options.precision } : undefined);
    const { built } = model[INTERNALS]();
    console.log(`\n${name} on "${options.backend}"${options.precision ? `, precision ${options.precision}` : ""}, batch ${network.batch}`);
    const dataset = new gw.data.Dataset(async () => network.sample(), { "batch": network.batch });
    dataset.add(...Array.from({ "length": network.batch }, (_, index) => index));
    const sample = network.sample();
    const shape = [network.batch, ...sample.x.shape];
    const host = new gw.data.Tensor(new (sample.x.dtype === "int32" ? Int32Array : Float32Array)(sizeOf(shape)), shape, { "dtype": sample.x.dtype });
    // On the device, so that the prediction gives its outputs there, as PyTorch's stay on the GPU.
    const input = await host.to(resource);
    host.dispose();
    const kinds = [
        ["a training step", () => model.fit(dataset, { "epochs": 1 }), built.train],
        ["an evaluation of a batch", () => model.evaluate(dataset), built.evaluate],
        ["a prediction of a batch, its outputs left on the device", async () => (await model.predict(input)).dispose(), built.predict]
    ];
    try {
        // Each kind once, so that every step is compiled, then eight seconds of the first: some
        // seconds after a process has compiled its steps on "vulkan", NVIDIA's driver on Windows
        // stalls the GPU once (half a second of work up to 9 times as slow, then less; nvidia-smi
        // hangs meanwhile; "cuda" has no such stall), and a kind measured then would carry it.
        for (const [, run] of kinds) {
            await run();
            await settle();
        }
        for (const [index, [title, run, step]] of kinds.entries()) {
            // Two seconds first: an idle GPU takes a second or so to reach its clocks.
            for (const start = performance.now(); performance.now() - start < (index === 0 ? 8000 : 2000);) {
                await run();
                await settle();
            }
            dispatches.length = 0;
            const start = performance.now();
            for (let index = 0; index < options.runs; index++) {
                await run();
                await settle();
            }
            const wall = (performance.now() - start) / options.runs;
            report(`${title} (${wall.toFixed(1)} ms by the clock)`, [...dispatches], options.runs, stepWork(step, network.batch), options);
        }
    } finally {
        input.dispose();
        dataset.dispose();
        await model.dispose();
        device.free(probe);
        await gw.backend.removeResource(resource);
    }
}

const options = parseOptions(process.argv.slice(2));
for (const name of options.names) {
    await profile(name, options);
}
