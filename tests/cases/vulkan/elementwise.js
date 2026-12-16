// Vulkan cases: element-wise work on the "vulkan" backend. Fused groups of ops of every dtype the
// device holds, float64 and the 8- and 16-bit integers in their own widths among them, run as one
// kernel each, as the interpreter; a group with more inputs than a kernel's push constants hold
// addresses for is split; random graphs agree; and a device opened without its optional features
// widens them as WebGPU does; and a value of 2.5 GiB, past WebGPU's limit of a binding, is
// calculated on, where the device holds a buffer that large (not lavapipe). The ops one at a time, in every dtype, are the conformance sweep's
// (conformance.js). Run in Node by tests/vulkan/vulkan-elementwise.test.js, and on "cuda", which
// writes their SPIR-V as PTX, by tests/cuda/cuda-elementwise.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { DeviceVariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor } from "../../../src/core/tensor/index.js";
import { caseList, check, compare, gpuBackend, newGraph, same, skipCase } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

const options = (backend) => ({ backend, "smallOnHost": false });

// The plan of a step on a device for a batch of 2, small work on the device too.
function planOf(device, graph, step) {
    const executable = new Executable(graph, step, { "backend": gpuBackend.name, device, "smallOnHost": false });
    try {
        return executable.plan(2);
    } finally {
        executable.dispose();
    }
}

// A graph of chains of element-wise ops over inputs of several dtypes, and its feeds.
function chains() {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 6]);
    const wide = ops.input("wide", [BATCH, 6], "float64");
    const bytes = ops.input("bytes", [BATCH, 6], "int8");
    const half = ops.input("half", [6], "float16");
    const fetches = [
        ops.tanh(ops.add(ops.mul(x, 0.5), ops.cast(bytes, "float32"))),
        ops.div(ops.exp(ops.neg(ops.abs(wide))), ops.add(ops.sqrt(ops.abs(wide)), 1)),
        ops.cast(ops.mul(ops.add(bytes, bytes), 3), "int8"),
        ops.select(ops.greater(wide, x), ops.sin(wide), ops.cast(ops.cos(x), "float64")),
        ops.mul(ops.add(half, ops.cast(x, "float16")), 2),
        ops.pow(ops.abs(wide), ops.cast(half, "float64"))
    ];
    const feeds = {
        "x": [[0.5, -1.25, 3, 7.5, -0.125, 100, 1, 2, -3, 4, -5, 6], [2, 6]],
        "wide": [[1e-300, -2.5, 1e5, 3.25, 1e300, -0, 0.1, -7, 12345.678, 1e-5, 2, -2], [2, 6], "float64"],
        "bytes": [[-128, 127, 5, -6, 64, 0, 1, -1, 100, -100, 3, 2], [2, 6], "int8"],
        "half": [[0.5, -1, 2, 0.25, 3, -0.75], [6], "float16"]
    };
    return { graph, fetches, feeds };
}

add("chains of element-wise ops over float32, float64, int8 and float16 run as fused kernels on the GPU, as the interpreter", async () => {
    await onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        const { device } = getResource(resource);
        const { graph, fetches, feeds } = chains();
        const plan = planOf(device, graph, { fetches });
        const units = plan.nodes.filter((node) => !["(shares memory)"].includes(node.kernel));
        check(units.every((node) => node.kernel.startsWith(`${gpuBackend.name}.`)), `every unit on the GPU: ${units.map((node) => node.kernel).join(", ")}`);
        check(units.filter((node) => node.kernel === `${gpuBackend.name}.generated`).length >= 4, "chains fused");
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, ...options(gpuBackend.name) });
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, "fusion": false, ...options(gpuBackend.name) });
    });
});

add("a device opened without its optional features widens float16 and the 8-bit integers, and leaves float64 to the host, with the same results", async () => {
    if (gpuBackend.name !== "vulkan") {
        skipCase(`"${gpuBackend.name}" has no optional features to open a device without`);
    }
    await onResource({ "backend": "vulkan", "options": { "features": [] } }, async (resource) => {
        const { device } = getResource(resource);
        same(device.storageDType("int8"), "int32", "int8 held as int32");
        const { graph, fetches, feeds } = chains();
        await compare(device, graph, { fetches }, feeds, { "tolerance": 1e-5, ...options(gpuBackend.name) });
    });
});

add("a group with more inputs than a kernel's push constants hold addresses for is split", async () => {
    await onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        const { device } = getResource(resource);
        const { graph, ops } = newGraph();
        const count = device.maxBindings + 4;
        const inputs = Array.from({ "length": count }, (_, index) => ops.input(`x${index}`, [BATCH, 3]));
        const total = inputs.reduce((sum, input) => ops.add(sum, input));
        const fused = planOf(device, graph, { "fetches": [total] }).nodes.filter((node) => node.op.startsWith("fused"));
        check(fused.length >= 2, `${fused.length} fused units`);
        check(fused.every((node) => node.kernel === `${gpuBackend.name}.generated`), "fused units on the GPU");
        const feeds = Object.fromEntries(inputs.map((_, index) => [`x${index}`, [[index, -index, 0.5], [1, 3]]]));
        same(await compare(device, graph, { "fetches": [total] }, feeds, options(gpuBackend.name)), [[(count * (count - 1)) / 2, -(count * (count - 1)) / 2, count / 2]], "sum");
    });
});

add("a value of 2.5 GiB, past WebGPU's 2 GiB a binding, is made, calculated on and summed on the GPU", async () => {
    await onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        const { device } = getResource(resource);
        // 671,088,640 floats: 2.5 GiB; every partial sum of whole numbers is exact in float32.
        const count = 5 * 2 ** 27;
        if (device.largestBuffer < count * 4) {
            skipCase(`${device.name} holds no buffer of 2.5 GiB (its largest: ${device.largestBuffer} bytes)`);
        }
        const { graph, ops } = newGraph();
        const x = ops.input("x", [1]);
        const large = ops.mul(ops.add(ops.broadcastTo(x, [count]), 1), 2);
        const step = { "fetches": [ops.reduceSum(large), ops.slice(large, 0, count - 3, 3)] };
        const executable = new Executable(graph, step, { "backend": gpuBackend.name, device });
        const variables = new DeviceVariableStore(graph, device);
        try {
            const plan = executable.plan(1);
            check(plan.nodes.every((node) => node.kernel.startsWith(`${gpuBackend.name}.`) || node.kernel === "(shares memory)"), plan.nodes.map((node) => node.kernel).join(", "));
            const input = new Tensor([0.5], [1]);
            const [sum, tail] = await executable.run({ "feeds": { "x": input }, variables });
            same(Array.from(await sum.data()), [count * 3], "the sum of 2.5 GiB of threes");
            same(Array.from(await tail.data()), [3, 3, 3], "its last elements");
            [input, sum, tail].forEach((tensor) => tensor.dispose());
        } finally {
            executable.dispose();
            variables.dispose();
        }
    });
});

add("random element-wise graphs: the GPU agrees with the interpreter", async () => {
    await onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        const { device } = getResource(resource);
        const random = new Random(11, "vulkan fuzz");
        const unary = ["neg", "abs", "relu", "tanh", "exp", "sigmoid"];
        const binary = ["add", "sub", "mul", "maximum", "minimum"];
        for (let trial = 0; trial < 30; trial++) {
            const { graph, ops } = newGraph();
            const pool = [ops.input("a", [BATCH, 4]), ops.input("b", [4], "float64"), ops.input("c", [BATCH, 1], "int32")];
            for (let step = 0; step < 12; step++) {
                const pick = () => pool[random.below(pool.length)];
                const kind = random.below(4);
                if (kind === 0) {
                    pool.push(ops[unary[random.below(unary.length)]](pick()));
                } else if (kind === 1) {
                    pool.push(ops.select(ops.greater(pick(), pick()), pick(), pick()));
                } else {
                    pool.push(ops[binary[random.below(binary.length)]](pick(), random.below(3) === 0 ? random.below(5) - 2 : pick()));
                }
            }
            await compare(device, graph, { "fetches": pool.slice(-4) }, {
                "a": [Array.from({ "length": 12 }, () => random.normal()), [3, 4]],
                "b": [Array.from({ "length": 4 }, () => random.normal()), [4], "float64"],
                "c": [[-2, 0, 3], [3, 1], "int32"]
            }, { "tolerance": 1e-4, ...options(gpuBackend.name) });
        }
    });
});
