// GPU cases: steps at several batch sizes (src/backend/webgpu/kernels/batch-sizes.js). A step's
// first batch size runs shaders made for it; other sizes run shaders that read the numbers that
// follow the batch size from parameters, compiled once for every size of the same structure, and
// agree with the interpreter as the first does.

import webgpu from "../../../src/backend/webgpu/index.js";
import { findGPU } from "../../../src/backend/webgpu/adapters.js";
import { generalPasses } from "../../../src/backend/webgpu/kernels/batch-sizes.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { DeviceVariableStore, VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Random } from "../../../src/core/random.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { agree, caseList, check, newGraph } from "./checks.js";

export const { cases, add } = caseList();

// The numbers that differed are remembered for each structure of source, which grew with every
// structure a device met. They are kept for the structures met most recently, as many as the
// device keeps pipelines (2 here). A shader whose number does not follow the batch size in its
// probes reads it from parameters only where its structure is remembered.
add("the structures of source whose numbers are remembered are bounded, the one met longest ago forgotten first", () => {
    const device = { "pipelineLimit": 2 };
    const build = (name, follows) => (batch = 8) => ({ "passes": [{ "source": `fn ${name}() -> u32 {\n    return ${follows ? batch : 8}u;\n}`, "workgroups": [1, 1, 1], "count": 1 }] });
    const general = (name, follows) => generalPasses(device, 8, build(name, follows))[0].general !== null;
    check(general("first", true) && general("second", true), "a number that follows the batch size is read from parameters");
    check(general("first", false), "a structure that is remembered reads its number from parameters");
    // The third structure pushes out the second: the first was met after it.
    check(general("third", true), "a third structure");
    check(!general("second", false), "the structure met longest ago is forgotten");
    check(general("first", false) && general("third", false), "the two met last are remembered");
});

// A device on the application's GPUDevice, whose shader sources are kept as they are compiled:
// { gpu, sources, close() }.
async function countedDevice(resource) {
    const device = await (await (await findGPU()).requestAdapter()).requestDevice();
    const sources = [];
    const create = device.createShaderModule.bind(device);
    device.createShaderModule = (descriptor) => {
        sources.push(descriptor.code);
        return create(descriptor);
    };
    const gpu = await webgpu.createDevice({ resource, device });
    return {
        gpu,
        sources,
        "close": () => {
            gpu.destroy();
            device.destroy();
        }
    };
}

// A dense layer, its activation and softmax, and what training sums over the batch: the bias's and
// the weights' gradients (a sum along the batch, and a product of the batch's transpose).
function denseGraph() {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 24]);
    const w = ops.input("w", [24, 16]);
    const b = ops.input("b", [16]);
    const h = ops.relu(ops.add(ops.matmul(x, w), b));
    return { graph, "fetches": [ops.softmax(h, 1), ops.reduceSum(h, [0]), ops.matmul(ops.transpose(x), h), ops.reduceMean(ops.mul(h, h))] };
}

add("a step at batch sizes after its first runs shaders that serve them all, as the interpreter", async () => {
    const { graph, fetches } = denseGraph();
    const counted = await countedDevice("test-batch-sizes");
    const executable = new Executable(graph, { fetches }, { "backend": "webgpu", "device": counted.gpu });
    const random = new Random(11, "batch-sizes");
    const numbers = (count) => Float32Array.from({ "length": count }, () => random.normal());
    const w = new Tensor(numbers(24 * 16), [24, 16]);
    const b = new Tensor(numbers(16), [16]);
    const general = (sources) => sources.filter((source) => source.includes("var<storage, read> parameters")).length;
    const compiled = [];
    try {
        for (const size of [8, 5, 3, 13, 1, 2, 8, 5]) {
            const before = counted.sources.length;
            const x = new Tensor(numbers(size * 24), [size, 24]);
            const feeds = { x, w, b };
            const expected = run(graph, { feeds, fetches, "variables": new VariableStore(graph) });
            const actual = await executable.run({ feeds, "variables": new DeviceVariableStore(graph, counted.gpu) });
            actual.forEach((tensor, index) => agree(tensor[VALUES], expected[index][VALUES], "float32", 1e-5, `fetch ${index} at batch ${size}`));
            [...actual, ...expected, x].forEach((tensor) => tensor.dispose());
            compiled.push({ size, "sources": counted.sources.slice(before) });
        }
    } finally {
        executable.dispose();
        [w, b].forEach((tensor) => tensor.dispose());
        counted.close();
    }
    const [first, second, ...later] = compiled;
    check(first.sources.length > 0 && general(first.sources) === 0, `the first batch size's shaders are its own: ${general(first.sources)} of ${first.sources.length} read parameters`);
    check(general(second.sources) > 0, `the second size's read parameters: ${general(second.sources)} of ${second.sources.length}`);
    // 13 has the structure of 5; 8 and 5 again have their shaders. Up to 4 rows, the products run on
    // the kernel of few rows (shaders/rows-product.js), whose shaders are their own.
    for (const { size, sources } of later.filter(({ size }) => size > 4)) {
        check(sources.length === 0, `batch ${size} compiles nothing: ${sources.length} shaders`);
    }
});

// Slices read where they are used (core/compiler/views.js) at several batch sizes: a step of a
// sequence through a reshape and two gates out of their sum.
add("a step whose units read slices where they are used serves every batch size, as the interpreter", async () => {
    const { graph, ops } = newGraph();
    const sequence = ops.input("sequence", [BATCH, 4, 8]);
    const sum = ops.add(ops.reshape(ops.slice(sequence, 1, 1, 1), [BATCH, 8]), ops.input("bias", [8]));
    const fetches = [ops.mul(ops.sigmoid(ops.slice(sum, -1, 0, 4)), ops.tanh(ops.slice(sum, -1, 4, 4)))];
    const counted = await countedDevice("test-batch-sizes-views");
    const executable = new Executable(graph, { fetches }, { "backend": "webgpu", "device": counted.gpu });
    const random = new Random(12, "batch-sizes views");
    const bias = new Tensor(Float32Array.from({ "length": 8 }, () => random.normal()), [8]);
    try {
        for (const size of [6, 3, 9, 1]) {
            const x = new Tensor(Float32Array.from({ "length": size * 32 }, () => random.normal()), [size, 4, 8]);
            const feeds = { "sequence": x, bias };
            const expected = run(graph, { feeds, fetches, "variables": new VariableStore(graph) });
            const actual = await executable.run({ feeds, "variables": new DeviceVariableStore(graph, counted.gpu) });
            actual.forEach((tensor, index) => agree(tensor[VALUES], expected[index][VALUES], "float32", 1e-5, `fetch ${index} at batch ${size}`));
            [...actual, ...expected, x].forEach((tensor) => tensor.dispose());
        }
    } finally {
        executable.dispose();
        bias.dispose();
        counted.close();
    }
    check(counted.sources.some((source) => source.includes("var<storage, read> parameters") && source.includes("let w0 = ")), "a shader that reads through a view serves other sizes");
});
