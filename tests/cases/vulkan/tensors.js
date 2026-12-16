// Vulkan cases: tensors on a "vulkan" resource. Values move to the GPU and back in every dtype,
// float64 too, in the dtype's own width where the GPU has the feature, and widened as WebGPU
// widens them where the device is opened without it; the GPU cases of tensors on any GPU that need
// no kernel (cases/webgpu/tensors.js, tensor-datasets.js); and a model on the resource, which runs
// every op there, predicting as the CPU; images read on the host for the resource.
// Run in Node by tests/vulkan/vulkan-tensors.test.js.

import gw from "../../../src/index.js";
import { getResource } from "../../../src/backend/resources.js";
import { agree, caseList, check, rejects, same } from "../webgpu/checks.js";
import { datasetCases } from "../webgpu/tensor-datasets.js";
import { onResource, tensorCases } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

// [dtype, values, the feature that keeps it in its own width, what it is held in with the
// feature, and without it].
const DTYPES = [
    ["float32", [1.5, -0, Infinity, -(2 ** -126), 3.4e38, NaN], null, "float32", "float32"],
    ["int32", [-(2 ** 31), 2 ** 31 - 1, 0, -7, 123456789, 1], null, "int32", "int32"],
    ["uint32", [0, 2 ** 32 - 1, 7, 2 ** 31, 65536, 1], null, "uint32", "uint32"],
    ["float64", [Math.PI, -1e300, 5e-324, -0, Infinity, NaN], "float64", "float64", null],
    ["float16", [1.5, -0, 65504, -(2 ** -24), 0.1, NaN], "float16", "float16", "float32"],
    ["bool", [1, 0, 1, 1, 0, 0], "int8", "bool", "bool"],
    ["int8", [-128, 127, 0, -1, 5, 64], "int8", "int8", "int32"],
    ["uint8", [0, 255, 128, 1, 7, 200], "int8", "uint8", "uint32"],
    ["int16", [-32768, 32767, 0, -300, 300, 1], "int16", "int16", "int32"],
    ["uint16", [0, 65535, 300, 1, 2, 40000], "int16", "uint16", "uint32"],
    ["fp8_e4m3", [0.5, -448, 448, 0, -0.015625, 3], "float16", "float16", "float32"],
    ["fp4_e2m1", [0.5, 1.5, -3, 6, -0, 4], "float16", "float16", "float32"],
    ["bfloat16", [1.5, -2, 3.140625, 0, 1e30, -1e-30], "int16", "bfloat16", "float32"],
    ["int4", [-8, 7, 0, -1, 3, 5], null, "int32", "int32"]
];

// Bytes a bool takes: one with 8-bit storage, else four.
const BYTES = { "float64": 8, "float32": 4, "int32": 4, "uint32": 4, "float16": 2, "bfloat16": 2, "int16": 2, "uint16": 2, "int8": 1, "uint8": 1 };

add("a tensor moves to the resource and back with its values in every dtype, float64 too, in its own width where the GPU has the feature, else widened", async () => {
    for (const features of [undefined, []]) {
        const configuration = { "backend": "vulkan", "options": features === undefined ? {} : { features } };
        await onResource(configuration, async (resource) => {
            const { device } = getResource(resource);
            for (const [dtype, values, feature, own, widened] of DTYPES) {
                const label = `${dtype}${features ? ", without the optional features" : ""}`;
                const held = feature === null || device.features.has(feature) ? own : widened;
                same(device.storageDType(dtype), held, `${label}: held as`);
                const host = new gw.data.Tensor(values, [2, 3], { dtype });
                if (held === null) {
                    await rejects(host.to(resource), (error) => error instanceof TypeError && error.message.includes(`cannot hold ${dtype}`), `${label}: refused`);
                    host.dispose();
                    continue;
                }
                const bytes = held === "bool" ? (device.features.has("int8") ? 1 : 4) : BYTES[held];
                same(device.byteLength(dtype, 6), Math.max(4, Math.ceil(6 * bytes / 4) * 4), `${label}: bytes of 6 values`);
                const expected = Array.from(await host.data());
                const moved = await host.to(resource);
                check(moved.resource === resource && moved.dtype === dtype, `${label}: where the tensor is`);
                same(Array.from(await moved.data()), expected, `${label}: values on the resource`);
                same(Array.from(await moved.bytes()), Array.from(await host.bytes()), `${label}: stored bytes`);
                const copy = await moved.to(resource);
                moved.dispose();
                const back = await copy.to("host");
                same(Array.from(await back.data()), expected, `${label}: values back on the host, from a copy on the resource`);
                [host, copy, back].forEach((tensor) => tensor.dispose());
            }
            for (const shape of [[], [0, 3]]) {
                const host = new gw.data.Tensor(shape.length === 0 ? [2.5] : [], shape);
                const moved = await host.to(resource);
                same(Array.from(await moved.data()), Array.from(await host.data()), `shape [${shape}]`);
                [host, moved].forEach((tensor) => tensor.dispose());
            }
        });
    }
});

add("a model on the resource runs its ops there, without a fallback, and predicts as the CPU; inputs on the resource give outputs there", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    await onResource({ "backend": "vulkan", "options": {} }, async (resource) => {
        // Layers of their own for each model: a layer belongs to one model at a time.
        const build = (resources) => {
            const input = new gw.layers.Input({ "shape": [3] });
            const output = new gw.layers.Dense({ "name": "dense", "units": 2, "activation": "relu" }).connect(input);
            return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.1 }), resources });
        };
        const onGpu = await build([resource]);
        const onCpu = await build([cpu]);
        await onGpu.setWeights(await onCpu.getWeights());
        const x = new gw.data.Tensor([1, 2, 3, -1, 0.5, 2], [2, 3]);
        const fromHost = await onGpu.predict(x);
        // The training step's work on the GPU (its small sums on the host), none on another resource.
        const kernels = onGpu.plan().nodes.map((node) => node.kernel);
        check(kernels.some((kernel) => kernel.startsWith("vulkan.dense.")) && kernels.every((kernel) => kernel.startsWith("vulkan.") || kernel.startsWith("js.") || kernel.startsWith("(")), kernels.join(", "));
        const expected = Array.from(await (await onCpu.predict(x)).data());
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

// A fixed bug: fromPixels() onto the resource read the images with the device's `pixels`, which
// this backend has none of, and threw a TypeError of a missing property.
add("fromPixels() onto the resource reads the images on the host, in any dtype, and toPixels() draws them back", async () => {
    await onResource({ "backend": "vulkan", "options": {} }, async (resource) => {
        const [width, height] = [3, 2];
        const data = Uint8ClampedArray.from({ "length": width * height * 4 }, (_, k) => (k * 37) % 256);
        for (const [dtype, channels] of [["float32", 3], ["uint8", 4], ["float64", 1]]) {
            const onHost = await gw.data.Tensor.fromPixels({ data, width, height }, { channels, dtype });
            const onGpu = await gw.data.Tensor.fromPixels({ data, width, height }, { channels, dtype, resource });
            check(onGpu.resource === resource && onGpu.dtype === dtype, `${dtype}: on the resource`);
            same(Array.from(await onGpu.data()), Array.from(await onHost.data()), `${dtype}, ${channels} channels: the host's values`);
            [onHost, onGpu].forEach((tensor) => tensor.dispose());
        }
        const image = await gw.data.Tensor.fromPixels({ data, width, height }, { "channels": 4, "dtype": "uint8", resource });
        const drawn = { "data": new Uint8ClampedArray(data.length), width, height };
        await image.toPixels(drawn);
        same(Array.from(drawn.data), Array.from(data), "drawn back");
        image.dispose();
    });
});

// The cases of tensors on any GPU that need no kernel of the GPU.
const SHARED = [
    "a tensor on the resource counts in gw.memory() until it is freed, and a removed resource's tensors are lost",
    "a copy on the device takes a range of one buffer into a range of another, and leaves the rest"
];
for (const { name, run } of [...tensorCases, ...datasetCases].filter((each) => SHARED.includes(each.name))) {
    add(name, () => run({ "backend": "vulkan", "options": {} }));
}
