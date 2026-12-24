// The prototype of a recurrent layer as one op (docs/plans/done/2026-12-23-recurrent-layers-as-one-op.md,
// step 1): an LSTM's forward pass over a whole sequence in one dispatch, a workgroup a sample, each
// invocation a column of the gates with its column of the recurrent kernel in registers, beside the
// layer as it is built today (its time steps unrolled into products and fused element-wise work).
// Both from the same weights, at the zoo's LSTM (64 units, series of 200 steps of 5 values, batch
// 32): a prediction's time by the clock, its input on the device, and how far the two part. The
// prototype is an op of this script's own (ops.define(), its decomposition the cells' arithmetic)
// with a kernel of its own on each GPU backend; nothing of it is in the library.
//
//   node tests/bench/kernels/recurrent-sequence.mjs
//   --backends vulkan,cuda,webgpu, --units 64 (at most 64: 4 x units invocations a workgroup),
//   --steps 200, --features 5, --batch 32, --seconds 2 (of predictions before the timed ones),
//   --ptx kernel.ptx (the kernel's PTX on "cuda", for ptxas -v: its registers and spills),
//   --profile 1 (in place of the times: one prediction's dispatches by kernel, timed by the device;
//   "vulkan" and "cuda": webgpu-profile.mjs times WebGPU's)
//
// It runs the sources (src/); "vulkan" and "cuda" need Node 26.9 or later, "webgpu" the webgpu package.

import { writeFileSync } from "node:fs";
import gw from "../../../src/index.js";
import { registerKernel } from "../../../src/backend/kernels.js";
import { getResource } from "../../../src/backend/resources.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { passesKernel as vulkanPassesKernel } from "../../../src/backend/vulkan/kernels/helpers.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { passesKernel as webgpuPassesKernel } from "../../../src/backend/webgpu/kernels/helpers.js";
import { shaderFor } from "../../../src/backend/webgpu/wgsl/index.js";

const options = { "backends": ["vulkan", "cuda", "webgpu"], "units": 64, "steps": 200, "features": 5, "batch": 32, "seconds": 2, "ptx": "", "profile": 0 };
const argv = process.argv.slice(2);
for (let index = 0; index < argv.length; index++) {
    const name = argv[index].replace(/^--/, "");
    if (!Object.hasOwn(options, name)) {
        throw new Error(`Unknown option ${argv[index]}. See the comment at the top of this file.`);
    }
    const value = argv[++index] ?? "";
    options[name] = name === "backends" ? value.split(",").filter((each) => each !== "") : name === "ptx" ? value : Number(value);
}
if (options.units > 64 || options.units % 1 !== 0) {
    throw new RangeError("--units: at most 64, so that a workgroup's 4 x units invocations stay within WebGPU's least limit of 256.");
}
options.backends = options.backends.filter((backend) => !options.profile || backend !== "webgpu");

// The op: the states of every step, [batch, steps, 2 * units] (the output, then the cell), from the
// input's part of every gate [batch, steps, 4 * units] and the recurrent kernel [units, 4 * units],
// the gates in Keras's order (input, forget, candidate, output), sigmoid and tanh, from zero states.
// The decomposition is what the LSTM layer's cells compute (src/layers/recurrent/cells.js).
gw.ops.define({
    "name": "lstmSequencePrototype",
    "inputs": ["projected", "recurrent"],
    "shape": ([projected]) => [projected[0], projected[1], projected[2] / 2],
    "dtype": ([projected]) => projected,
    "decompose": (ops, [projected, recurrent]) => {
        const [batch, steps, width] = projected.shape;
        const units = width / 4;
        const gate = (value, index) => ops.slice(value, -1, index * units, units);
        let output = null;
        let cell = null;
        const states = [];
        for (let step = 0; step < steps; step++) {
            const part = ops.reshape(ops.slice(projected, 1, step, 1), [batch, width]);
            const sum = output === null ? part : ops.add(part, ops.matmul(output, recurrent));
            const added = ops.mul(ops.sigmoid(gate(sum, 0)), ops.tanh(gate(sum, 2)));
            cell = cell === null ? added : ops.add(ops.mul(ops.sigmoid(gate(sum, 1)), cell), added);
            output = ops.mul(ops.sigmoid(gate(sum, 3)), ops.tanh(cell));
            states.push(ops.reshape(ops.concat([output, cell], 1), [batch, 1, 2 * units]));
        }
        return ops.concat(states, 1);
    }
});

// The last source built for each backend, and its target: for --ptx.
const built = new Map();

// The kernel's one pass: a workgroup a sample, 4 x units invocations, each a column j of the gates.
// It keeps its column of the recurrent kernel in registers (w0, w1, ...), adds the state's product
// to its part of the input's, applies its gate's function, and the invocations of the first units
// make a unit's cell and output from its four gates: two barriers a step, no dispatch between steps.
function sequencePasses(node, target, backend) {
    const shader = shaderFor(target);
    const [projected, recurrent] = node.inputs;
    const [batch, steps, width] = projected.shape;
    const units = width / 4;
    const rows = Array.from({ "length": units }, (_, k) => k);
    const lines = [
        ...shader.buffers([projected.dtype, recurrent.dtype], [node.output.dtype]),
        "",
        `var<workgroup> state: array<f32, ${units}>;`,
        `var<workgroup> gates: array<f32, ${width}>;`,
        "",
        `@compute @workgroup_size(${width})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) j: u32) {",
        "    let b = group.x;",
        ...rows.map((k) => `    let w${k} = input1[${k * width}u + j];`),
        `    if (j < ${units}u) {`,
        "        state[j] = 0.0;",
        "    }",
        "    var cell = 0.0;",
        `    let candidate = j / ${units}u == 2u;`,
        "    workgroupBarrier();",
        `    for (var t = 0u; t < ${steps}u; t++) {`,
        `        var sum = input0[(b * ${steps}u + t) * ${width}u + j];`,
        ...rows.map((k) => `        sum = sum + state[${k}] * w${k};`),
        "        if (candidate) {",
        `            gates[j] = ${shader.tanh("sum", "f32")};`,
        "        } else {",
        `            gates[j] = ${shader.sigmoid("sum", "f32")};`,
        "        }",
        "        workgroupBarrier();",
        `        if (j < ${units}u) {`,
        `            cell = gates[${units}u + j] * cell + gates[j] * gates[${2 * units}u + j];`,
        `            let output = gates[${3 * units}u + j] * ${shader.tanh("cell", "f32")};`,
        "            state[j] = output;",
        `            let at = (b * ${steps}u + t) * ${2 * units}u + j;`,
        "            output0[at] = output;",
        `            output0[at + ${units}u] = cell;`,
        "        }",
        "        workgroupBarrier();",
        "    }",
        "}"
    ];
    const source = shader.source(lines);
    built.set(backend, { source, target });
    return { "passes": [{ source, "workgroups": [batch, 1, 1], "count": batch }], "scratch": 0 };
}


const OP = "lstmSequencePrototype";
registerKernel({ "name": `webgpu.${OP}.loop`, ...webgpuPassesKernel(OP, (node, target) => sequencePasses(node, target, "webgpu"), { "dtypes": ["float32"], "cost": () => 0.1 }) });
for (const backend of ["vulkan", "cuda"]) {
    registerKernel({ "name": `${backend}.${OP}.loop`, ...vulkanPassesKernel(OP, (node, target) => sequencePasses(node, target, backend), { "dtypes": ["float32"], "cost": () => 0.1, backend }) });
}

// The prototype as a layer, its weights named as the LSTM layer's, so that one model's weights set
// the other's: the input's product for all steps, then the op, then the last step's output.
class SequenceLSTM extends gw.layers.Layer {
    constructor(layerOptions) {
        super(layerOptions);
        this.units = layerOptions.units;
    }

    build([shape]) {
        const width = 4 * this.units;
        this.kernel = this.addVariable("kernel", [shape[1], width], { "initializer": new gw.initializers.GlorotUniform() });
        this.recurrentKernel = this.addVariable("recurrentKernel", [this.units, width], { "initializer": new gw.initializers.Orthogonal() });
        this.bias = this.addVariable("bias", [width], { "initializer": new gw.initializers.Zeros() });
    }

    call([x], ops) {
        const [batch, steps] = x.shape;
        const projected = ops.add(ops.matmul(x, ops.read(this.kernel)), ops.read(this.bias));
        const states = ops[OP](projected, ops.read(this.recurrentKernel));
        return ops.slice(ops.reshape(ops.slice(states, 1, steps - 1, 1), [batch, 2 * this.units]), 1, 0, this.units);
    }
}

// A model of the zoo's LSTM's shape on `resource`: the recurrent layer, then a Dense layer of one.
async function modelOf(Recurrent, resource) {
    const input = new gw.layers.Input({ "shape": [options.steps, options.features] });
    const recurrent = new Recurrent({ "units": options.units, "name": "lstm" }).connect(input);
    const head = new gw.layers.Dense({ "units": 1, "name": "head" }).connect(recurrent);
    return gw.model.create({ "inputs": [input], "outputs": [head], "resources": [resource] });
}

// A prediction's values, read back: which waits for its work, and for its dispatches' timings.
async function predicted(model, input) {
    const output = await model.predict(input);
    return output.data().finally(() => output.dispose());
}

// The ms of a prediction (the least of 3 rounds of 20, after options.seconds of them), and its values.
async function timed(model, input) {
    for (const start = performance.now(); performance.now() - start < options.seconds * 1000;) {
        await predicted(model, input);
    }
    const times = [];
    for (let round = 0; round < 3; round++) {
        const start = performance.now();
        for (let call = 0; call < 20; call++) {
            await predicted(model, input);
        }
        times.push((performance.now() - start) / 20);
    }
    return { "ms": Math.min(...times), "values": await predicted(model, input) };
}

// One prediction's dispatches by kernel, as the device timed them: [kernel, [count, GPU ms]], the most first.
async function kernelsOf(model, input, dispatches) {
    await predicted(model, input);
    dispatches.length = 0;
    await predicted(model, input);
    const by = new Map();
    for (const { label, ms } of dispatches) {
        const kernel = label?.kernel ?? "(no label)";
        by.set(kernel, [(by.get(kernel)?.[0] ?? 0) + 1, (by.get(kernel)?.[1] ?? 0) + ms]);
    }
    return [...by].sort((a, b) => b[1][1] - a[1][1]);
}

const { batch, steps, features } = options;
let seed = 12345;
const random = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648) * 2 - 1;
const samples = new gw.data.Tensor(Float32Array.from({ "length": batch * steps * features }, random), [batch, steps, features]);
console.log(`An LSTM of ${options.units} units over ${steps} steps of ${features} values, batch ${batch}: ms a prediction`);
for (const backend of options.backends) {
    let resource;
    try {
        resource = await gw.backend.addResource({ backend });
    } catch (error) {
        console.log(`  "${backend}": not here (${error.message.split("\n")[0]})`);
        continue;
    }
    const dispatches = [];
    if (options.profile) {
        // Before the models, so that their plans label their dispatches.
        getResource(resource).device.timing = { "record": (label, ms) => dispatches.push({ label, ms }) };
    }
    const unrolled = await modelOf(gw.layers.LSTM, resource);
    const prototype = await modelOf(SequenceLSTM, resource);
    await prototype.setWeights(await unrolled.getWeights(), { "strict": true });
    const input = await samples.to(resource);
    if (options.profile) {
        for (const [name, model] of [["the layer as built today", unrolled], ["one dispatch for the sequence", prototype]]) {
            const kernels = await kernelsOf(model, input, dispatches);
            const total = kernels.reduce((sum, [, [, ms]]) => sum + ms, 0);
            console.log(`  "${backend}", ${name}: ${kernels.reduce((sum, [, [count]]) => sum + count, 0)} dispatches, ${(1000 * total).toFixed(1)} us of GPU`);
            for (const [kernel, [count, ms]] of kernels.slice(0, 6)) {
                console.log(`    ${(1000 * ms).toFixed(1).padStart(8)} us ${String(count).padStart(5)}  ${kernel}`);
            }
        }
    } else {
        const before = await timed(unrolled, input);
        const after = await timed(prototype, input);
        const parted = before.values.reduce((largest, value, index) => Math.max(largest, Math.abs(value - after.values[index])), 0);
        const largest = before.values.reduce((most, value) => Math.max(most, Math.abs(value)), 0);
        console.log(`  "${backend}": the layer as built today ${before.ms.toFixed(3)}, one dispatch for the sequence ${after.ms.toFixed(3)}`
            + ` (${(before.ms / after.ms).toFixed(2)} times as fast); the predictions part by ${parted.toExponential(2)} (largest ${largest.toFixed(4)})`);
    }
    if (backend === "cuda" && options.ptx !== "") {
        const { source, target } = built.get("cuda");
        writeFileSync(options.ptx, writePtx(compileWgsl(source, target).words, { "capability": target.capability, "isa": target.isa }).ptx);
        console.log(`  the kernel's PTX on "cuda": ${options.ptx}`);
    }
    input.dispose();
    unrolled.dispose();
    prototype.dispose();
    await gw.backend.removeResource(resource);
}
samples.dispose();
