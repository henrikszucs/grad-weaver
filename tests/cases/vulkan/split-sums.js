// Vulkan cases: sums split among workgroups and added up in one pass, by the last workgroup to
// finish (docs/plans/done/2026-12-17-rest-of-the-gap.md, Part 1): the compiler's atomics and its fence
// of the device's scope (src/backend/vulkan/wgsl/atomics.js; on "cuda", src/backend/cuda/ptx/
// atomics.js), with many workgroups and dispatches one after another that share their partial
// sums and their count; and the split reductions and variances in one pass (src/backend/webgpu/
// shaders/last-workgroup.js), in one level and two, as the interpreter (on "cuda" the variances
// alone: its target's onePassSaves; its sums keep two passes); and a batch normalization's mean and
// variance in one kernel (src/core/compiler/statistics.js). Run in Node by
// tests/vulkan/vulkan-split-sums.test.js, and on "cuda" by tests/cuda/cuda-split-sums.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { caseList, check, compare, gpuBackend, newGraph, same } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

// On a device of the backend the runner names: "vulkan", or "cuda", which writes the SPIR-V as PTX.
const onDevice = (run) => onResource({ "backend": gpuBackend.name, "options": {} }, (resource) => run(getResource(resource).device));

// Each workgroup sums its 64 values into partials[w] and counts itself in; the last to count adds
// the partial sums up (read as atomics, past the caches), resets the count for the next dispatch,
// and writes the sum and how many of its invocations counted themselves in workgroup memory.
const GROUPS = 4096;
const LAST_SUM = [
    "@group(0) @binding(0) var<storage, read> values: array<f32>;",
    "@group(0) @binding(1) var<storage, read_write> partials: array<atomic<u32>>;",
    "@group(0) @binding(2) var<storage, read_write> counter: array<atomic<u32>>;",
    "@group(0) @binding(3) var<storage, read_write> tickets: array<u32>;",
    "@group(0) @binding(4) var<storage, read_write> output0: array<f32>;",
    "var<workgroup> partial: array<f32, 64>;",
    "var<workgroup> last: u32;",
    "var<workgroup> arrived: atomic<u32>;",
    "@compute @workgroup_size(64)",
    "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
    "    let w = group.x;",
    "    if (local.x == 0u) { atomicStore(&arrived, 0u); }",
    "    workgroupBarrier();",
    "    atomicAdd(&arrived, 1u);",
    "    partial[local.x] = values[w * 64u + local.x];",
    "    workgroupBarrier();",
    "    for (var width = 32u; width > 0u; width = width / 2u) { if (local.x < width) { partial[local.x] += partial[local.x + width]; } workgroupBarrier(); }",
    "    if (local.x == 0u) {",
    "        atomicStore(&partials[w], bitcast<u32>(partial[0]));",
    "        deviceFence();",
    "        let ticket = atomicAdd(&counter[0], 1u);",
    "        tickets[w] = ticket;",
    `        last = select(0u, 1u, ticket == ${GROUPS - 1}u);`,
    "        deviceFence();",
    "    }",
    "    workgroupBarrier();",
    "    if (last == 1u) {",
    "        deviceFence();",
    "        var sum = 0.0;",
    `        for (var k = local.x; k < ${GROUPS}u; k += 64u) { sum += bitcast<f32>(atomicLoad(&partials[k])); }`,
    "        partial[local.x] = sum;",
    "        workgroupBarrier();",
    "        for (var width = 32u; width > 0u; width = width / 2u) { if (local.x < width) { partial[local.x] += partial[local.x + width]; } workgroupBarrier(); }",
    "        if (local.x == 0u) {",
    "            output0[0] = partial[0];",
    "            output0[1] = f32(atomicLoad(&arrived));",
    "            atomicStore(&counter[0], 0u);",
    "        }",
    "    }",
    "}"
].join("\n");

add("atomics and the fence of the device's scope: the last of 4,096 workgroups adds up the sums all wrote, in three dispatches that share them and their count", () => onDevice(async (device) => {
    const pipeline = device.pipeline(compileWgsl(LAST_SUM, device.target).words);
    const runs = 3;
    // Whole numbers, so that every order of adding them gives the same sum.
    const inputs = Array.from({ "length": runs }, (_, run) => Float32Array.from({ "length": GROUPS * 64 }, (_, k) => ((k * (run + 3)) % 13) - 6 + run));
    const shared = [GROUPS * 4, 4, GROUPS * 4].map((bytes) => device.allocate(bytes));
    const [partials, counter, tickets] = shared;
    device.write(counter, new Uint32Array(1), "uint32");
    const own = inputs.map((values) => {
        const buffer = device.allocate(values.byteLength);
        device.write(buffer, values, "float32");
        return [buffer, device.allocate(8)];
    });
    for (const [values, output] of own) {
        const addresses = BigUint64Array.from([values, partials, counter, tickets, output], (buffer) => buffer.address);
        device.dispatch(pipeline, new Uint8Array(addresses.buffer), [GROUPS, 1, 1]);
    }
    const reads = [...own.map(([, output]) => device.read(output, "float32", 2)), device.read(counter, "uint32", 1), device.read(tickets, "uint32", GROUPS)];
    await device.submit();
    const results = await Promise.all(reads);
    [...shared, ...own.flat()].forEach((buffer) => device.free(buffer));
    inputs.forEach((values, run) => {
        same(Array.from(results[run]), [values.reduce((sum, value) => sum + value, 0), 64], `dispatch ${run + 1}: the sum of every workgroup's, and the invocations that counted themselves in workgroup memory`);
    });
    same(Array.from(results[runs]), [0], "the count reset by the last workgroup, for the next dispatch");
    const sorted = Array.from(results[runs + 1]).sort((a, b) => a - b);
    check(sorted.every((ticket, k) => ticket === k), "each workgroup's count a number of its own");
}));

const values = (count, seed) => Array.from({ "length": count }, (_, k) => (((k * 7 + seed * 13) % 33) - 16) / 8);

// The kernels of a step's plan at a batch size, small work on the device too, a line per unit.
function kernelsOf(device, graph, step, batch = undefined) {
    const executable = new Executable(graph, step, { "backend": gpuBackend.name, device, "smallOnHost": false });
    try {
        return executable.plan(batch).nodes.map((node) => `${node.op}: ${node.kernel}`);
    } finally {
        executable.dispose();
    }
}

add("split sums and variances in one pass, of columns and of long rows, in one level and two, as the interpreter, and again once their inputs change", () => onDevice(async (device) => {
    const { graph, ops } = newGraph();
    // 16 columns of 16,384 rows: 256 chunks, in two levels; 1,024 columns of 512: 16 chunks, one;
    // 2 rows of 4,300,000: 1,050 chunks, two; integers, 512 columns of 512 rows: 128 chunks, two.
    const columns = graph.addVariable("columns", [128, 128, 16], { "initialValue": values(128 * 128 * 16, 1) });
    const wide = graph.addVariable("wide", [512, 1024], { "initialValue": values(512 * 1024, 2) });
    const rows = graph.addVariable("rows", [2, 4300000], { "initialValue": values(2 * 4300000, 3) });
    const counts = graph.addVariable("counts", [512, 512], { "dtype": "int32", "initialValue": Array.from({ "length": 512 * 512 }, (_, k) => (k * 37) % 1001 - 500) });
    const fetches = [
        ops.reduceSum(ops.read(columns), [0, 1]),
        ops.reduceMax(ops.read(columns), [0, 1]),
        ops.variance(ops.read(columns), [0, 1]),
        ops.reduceMean(ops.read(wide), [0]),
        // Of another value than the mean's, which would join it in one kernel (the case below).
        ops.variance(ops.mul(ops.read(wide), 2), [0]),
        ops.reduceSum(ops.read(rows), [1]),
        ops.variance(ops.read(rows), [1]),
        ops.reduceSum(ops.read(counts), [0])
    ];
    // Each run's inputs differ from the last's: a counter not set back would leave the results of
    // the run before.
    ops.assign(columns, ops.add(ops.read(columns), 0.5));
    ops.assign(wide, ops.mul(ops.read(wide), -2));
    ops.assign(rows, ops.add(ops.read(rows), 0.25));
    ops.assign(counts, ops.add(ops.read(counts), 3));
    const assigns = graph.nodes.filter((node) => node.op === "assign");
    const kernels = kernelsOf(device, graph, { fetches, assigns });
    for (const op of ["reduceSum", "reduceMax", "reduceMean"]) {
        check(kernels.some((line) => line.startsWith(`${op}:`) && line.endsWith(".split")), `${op} split: ${kernels.join("; ")}`);
    }
    check(kernels.filter((line) => line.startsWith("variance:")).length === 3, `three variances: ${kernels.join("; ")}`);
    // Sums of float32 in another order: within a few roundings of their size; the integers exactly.
    await compare(device, graph, { fetches, assigns }, {}, { "backend": gpuBackend.name, "tolerance": (dtype) => (dtype === "int32" ? 0 : 2 ** -12) });
}));

add("a value's mean and variance over the same axes are one kernel, of float32 and of bfloat16, of columns and of rows, as the interpreter", () => onDevice(async (device) => {
    const { graph, ops } = newGraph();
    const columns = ops.input("columns", [BATCH, 8, 8, 64]);
    const narrow = ops.cast(ops.input("narrow", [BATCH, 8, 8, 64], "bfloat16"), "float32");
    const rows = ops.input("rows", [4, 6000]);
    const fetches = [
        ops.reduceMean(columns, [0, 1, 2]), ops.variance(columns, [0, 1, 2]),
        ops.variance(narrow, [0, 1, 2]), ops.reduceMean(narrow, [0, 1, 2]),
        ops.reduceMean(rows, [1], true), ops.variance(rows, [1], true)
    ];
    const batch = 16;
    const kernels = kernelsOf(device, graph, { fetches }, batch);
    check(kernels.filter((line) => line.endsWith(".statistics.moments")).length === 3, `three of one kernel each: ${kernels.join("; ")}`);
    const feeds = {
        "columns": [values(batch * 4096, 1).map((value) => value + 1000), [batch, 8, 8, 64]],
        "narrow": [values(batch * 4096, 2), [batch, 8, 8, 64], "bfloat16"],
        "rows": [values(24000, 3), [4, 6000]]
    };
    // Values near 1,000 keep the variance's accuracy (Welford's moments, not squares less a square).
    await compare(device, graph, { fetches }, feeds, { "backend": gpuBackend.name, "tolerance": 2 ** -12, "smallOnHost": false });
}));
