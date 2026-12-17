// Vulkan cases: conv2d, conv2dTranspose and conv2dKernelGradient of bfloat16 and float16 images on
// the matrix units (src/backend/vulkan/kernels/conv-matrices.js, on matrix-template.js), against
// float32's in the interpreter of the same values: strides, both paddings, dilations, a 7 x 7
// kernel and a 1 x 1 of more out channels than a tile, of sizes that are not of the kernel's tiles,
// strided transposes by phases (conv-phases-matrices.js), one with phases that have no taps, an image
// of 3 channels (conv-words.js: conv2d and its kernel's gradient; its transpose on the tiled kernel),
// and a kernel's gradient whose sum is split into chunks. Each result within a rounding of the
// dtype of the largest. Skipped where the device has no such matrices. Run in Node
// by tests/vulkan/vulkan-convolutions.test.js, and on "cuda" by tests/cuda/cuda-convolutions.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { caseList, check, gpuBackend, newGraph, skipCase } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

// [the image's shape, the kernel's, strides, padding, dilations].
const SHAPES = [
    [[2, 9, 11, 16], [3, 3, 16, 24], [1, 1], "same", [1, 1]],
    [[2, 14, 13, 32], [3, 3, 32, 64], [2, 2], "same", [1, 1]],
    [[1, 8, 8, 64], [1, 1, 64, 136], [1, 1], "valid", [1, 1]],
    [[2, 10, 10, 8], [3, 3, 8, 16], [1, 1], "valid", [2, 2]],
    [[2, 15, 15, 16], [7, 7, 16, 8], [2, 2], "same", [1, 1]],
    // ResNet-50's first layer: 3 channels, read a value at a time (conv-words.js), a 7 x 7 kernel of stride 2.
    [[2, 23, 22, 3], [7, 7, 3, 16], [2, 2], "same", [1, 1]],
    // A 1 x 1 kernel of stride 2 (ResNet-50's shortcuts): its transpose by phases, three of four without taps.
    [[2, 9, 10, 16], [1, 1, 16, 24], [2, 2], "valid", [1, 1]],
    // 3 tiles of results, a sum of 4,096 positions: its kernel's gradient in 16 chunks.
    [[4, 32, 32, 16], [3, 3, 16, 16], [1, 1], "same", [1, 1]]
];

const size = (shape) => shape.reduce((a, b) => a * b, 1);

// conv2d (or conv2dTranspose of its result's shape) of a case on the device in `dtype`, against
// float32's of the same values: within `tolerance` of the largest result.
async function compareOp(device, op, [image, kernel, strides, padding, dilations], dtype, tolerance) {
    const build = (as) => {
        const { graph, ops } = newGraph();
        const input = (name, shape) => (as === dtype ? ops.input(name, shape, dtype) : ops.cast(ops.input(name, shape, dtype), as));
        const k = input("k", kernel);
        // The convolution, which only gives its result's shape to the transpose.
        const x = input("x", image);
        const forward = ops.conv2d(x, k, strides, padding, dilations);
        if (op === "conv2d") {
            return { graph, "fetch": forward, "shapes": { "x": image, "k": kernel } };
        }
        const g = input("g", forward.shape);
        if (op === "conv2dKernelGradient") {
            return { graph, "fetch": ops.conv2dKernelGradient(x, g, [kernel[0], kernel[1]], strides, padding, dilations), "shapes": { "x": image, "g": forward.shape } };
        }
        const transposed = ops.conv2dTranspose(g, k, [image[1], image[2]], strides, padding, dilations);
        return { graph, "fetch": transposed, "shapes": { "g": forward.shape, "k": kernel } };
    };
    const wide = build("float32");
    const feeds = Object.fromEntries(Object.entries(wide.shapes).map(([name, shape], n) => [name, new Tensor(Array.from({ "length": size(shape) }, (_, k) => Math.sin(k * 0.37 + n) / 2), shape, { dtype })]));
    const [expected] = run(wide.graph, { feeds, "fetches": [wide.fetch] });
    const narrow = build(dtype);
    const executable = new Executable(narrow.graph, { "fetches": [narrow.fetch] }, { "backend": gpuBackend.name, device, "kernels": { [op]: `${gpuBackend.name}.${op}.${dtype}Matrices` } });
    try {
        const [actual] = await executable.run({ feeds });
        const [e, got] = [expected[VALUES], actual[VALUES]];
        const largest = e.reduce((most, value) => Math.max(most, Math.abs(value)), 0);
        const worst = e.reduce((most, value, k) => Math.max(most, Math.abs(got[k] - value)), 0);
        check(worst <= tolerance * largest, `${op} of ${dtype} ${image} * ${kernel}: ${worst} from float32's, more than ${tolerance} of ${largest}`);
        actual.dispose();
    } finally {
        executable.dispose();
        expected.dispose();
        Object.values(feeds).forEach((tensor) => tensor.dispose());
    }
}

const withMatrices = (dtype, test) => onResource({ "backend": gpuBackend.name, "options": {} }, (resource) => {
    const { device } = getResource(resource);
    if (!device.target[dtype === "float16" ? "cooperativeMatrix" : "bfloat16Matrix"]) {
        skipCase(`${device.name} has no cooperative matrices of ${dtype}`);
    }
    return test(device);
});

for (const [dtype, tolerance] of [["bfloat16", 2 ** -7], ["float16", 2 ** -10]]) {
    for (const op of ["conv2d", "conv2dTranspose", "conv2dKernelGradient"]) {
        add(`${op} of ${dtype} on the matrix units: strides, paddings, dilations, kernels of 1 x 1 to 7 x 7, as float32's`, () => withMatrices(dtype, async (device) => {
            // An image of channels not a multiple of 8: conv2d's and its kernel's gradient's alone.
            for (const shape of SHAPES.filter(([image]) => op !== "conv2dTranspose" || image[3] % 8 === 0)) {
                await compareOp(device, op, shape, dtype, tolerance);
            }
        }));
    }
}
