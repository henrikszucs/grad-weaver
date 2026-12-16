// CUDA cases: tensors on a "cuda" resource. Values move to the GPU and back in every dtype, each in
// its own width (float64, float16 and the 8- and 16-bit integers too), as the "vulkan" backend
// holds them on a device with every feature; the GPU cases of tensors on any GPU that need no
// kernel (cases/webgpu/tensors.js, tensor-datasets.js); and a model on the resource, which runs its
// ops there and predicts as the CPU.
// Run in Node by tests/cuda/cuda-tensors.test.js.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { agree, caseList, check, same } from "../webgpu/checks.js";
import { datasetCases } from "../webgpu/tensor-datasets.js";
import { onResource, tensorCases } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

const CUDA = { "backend": "cuda", "options": {} };

// [dtype, values, what the device holds it in, bytes a value takes].
const DTYPES = [
    ["float32", [1.5, -0, Infinity, -(2 ** -126), 3.4e38, NaN], "float32", 4],
    ["float64", [Math.PI, -1e300, 5e-324, -0, Infinity, NaN], "float64", 8],
    ["float16", [1.5, -0, 65504, -(2 ** -24), 0.1, NaN], "float16", 2],
    ["int32", [-(2 ** 31), 2 ** 31 - 1, 0, -7, 123456789, 1], "int32", 4],
    ["uint32", [0, 2 ** 32 - 1, 7, 2 ** 31, 65536, 1], "uint32", 4],
    ["bool", [1, 0, 1, 1, 0, 0], "bool", 1],
    ["int8", [-128, 127, 0, -1, 5, 64], "int8", 1],
    ["uint8", [0, 255, 128, 1, 7, 200], "uint8", 1],
    ["int16", [-32768, 32767, 0, -300, 300, 1], "int16", 2],
    ["uint16", [0, 65535, 300, 1, 2, 40000], "uint16", 2],
    ["fp8_e4m3", [0.5, -448, 448, 0, -0.015625, 3], "float16", 2],
    ["bfloat16", [1.5, -2, 3.140625, 0, 1e30, -1e-30], "bfloat16", 2],
    ["int4", [-8, 7, 0, -1, 3, 5], "int32", 4]
];

add("a tensor moves to the resource and back with its values in every dtype, each in its own width", async () => {
    await onResource(CUDA, async (resource) => {
        const { device } = getResource(resource);
        for (const [dtype, values, held, bytes] of DTYPES) {
            same(device.storageDType(dtype), held, `${dtype}: held as`);
            same(device.byteLength(dtype, 6), Math.max(4, Math.ceil(6 * bytes / 4) * 4), `${dtype}: bytes of 6 values`);
            const host = new gw.data.Tensor(values, [2, 3], { dtype });
            const expected = Array.from(await host.data());
            const moved = await host.to(resource);
            check(moved.resource === resource && moved.dtype === dtype, `${dtype}: where the tensor is`);
            same(Array.from(await moved.data()), expected, `${dtype}: values on the resource`);
            same(Array.from(await moved.bytes()), Array.from(await host.bytes()), `${dtype}: stored bytes`);
            const copy = await moved.to(resource);
            moved.dispose();
            const back = await copy.to("host");
            same(Array.from(await back.data()), expected, `${dtype}: values back on the host, from a copy on the resource`);
            [host, copy, back].forEach((tensor) => tensor.dispose());
        }
        for (const shape of [[], [0, 3]]) {
            const host = new gw.data.Tensor(shape.length === 0 ? [2.5] : [], shape);
            const moved = await host.to(resource);
            same(Array.from(await moved.data()), Array.from(await host.data()), `shape [${shape}]`);
            [host, moved].forEach((tensor) => tensor.dispose());
        }
    });
});

add("a model on the resource runs its ops there, without a fallback, and predicts as the CPU; inputs on the resource give outputs there", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    await onResource(CUDA, async (resource) => {
        const build = (resources) => {
            const input = new gw.layers.Input({ "shape": [3] });
            const output = new gw.layers.Dense({ "name": "dense", "units": 2, "activation": "relu" }).connect(input);
            return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1 }), resources });
        };
        const onGpu = await build([resource]);
        const onCpu = await build([cpu]);
        await onGpu.setWeights(await onCpu.getWeights());
        // The training step's work on the GPU (its small sums on the host), none on another resource.
        const kernels = onGpu.plan().nodes.map((node) => node.kernel);
        check(kernels.some((kernel) => kernel.startsWith("cuda.dense.")) && kernels.every((kernel) => kernel.startsWith("cuda.") || kernel.startsWith("js.") || kernel.startsWith("(")), kernels.join(", "));
        const x = new gw.data.Tensor([1, 2, 3, -1, 0.5, 2], [2, 3]);
        const expected = Array.from(await (await onCpu.predict(x)).data());
        const fromHost = await onGpu.predict(x);
        agree(await fromHost.data(), expected, "float32", 1e-6, "the CPU's predictions");
        const moved = await x.to(resource);
        const fromGpu = await onGpu.predict(moved);
        check(fromGpu.resource === resource, "inputs on the resource give outputs there");
        agree(await fromGpu.data(), expected, "float32", 1e-6, "and the same values");
        [x, moved, fromHost, fromGpu].forEach((tensor) => tensor.dispose());
        [onGpu, onCpu].forEach((model) => model.dispose());
    });
    await gw.backend.removeResource(cpu);
});

// The cases of tensors on any GPU that need no kernel of the GPU.
const SHARED = [
    "a tensor on the resource counts in gw.memory() until it is freed, and a removed resource's tensors are lost",
    "a copy on the device takes a range of one buffer into a range of another, and leaves the rest"
];
for (const { name, run } of [...tensorCases, ...datasetCases].filter((each) => SHARED.includes(each.name))) {
    add(name, () => run(CUDA));
}
