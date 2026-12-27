// GPU cases: the tiled products in the largest blocks of results an invocation takes: 8 x 8 where
// the device's workgroup memory holds tiles of 128 (largestBlock of its target: on the RTX 3090
// "vulkan"'s and "cuda"'s, and "webgpu"'s where the adapter gives a kernel 17 KB or more and runs
// on a GPU; lavapipe's and SwiftShader's take 4 x 4), for products with enough tiles (blockingOf() in
// src/backend/webgpu/shaders/blocks.js): matmul, dense and a product of transposes, of sizes that
// are not multiples of a tile, as the interpreter, on a device as the backend makes it (with 64
// workgroups to keep it busy, as "vulkan" has it); products of few columns in workgroups of their
// shape, blocks of 8 x 8 in two stages (tiled-stages.js), and products of many tiles of columns
// whose workgroups take them in bands of rows (tiled-order.js), on a device whose target asks for
// one workgroup; the convolutions' kernel gradients split in blocks of 8 x 8 (split-product.js).
// The conformance sweep's products are too small to take them. Run on "webgpu" in
// Node by tests/gpu/webgpu-products.test.js and in a browser, on
// "vulkan" by tests/vulkan/vulkan-products.test.js, on "cuda" by tests/cuda/cuda-products.test.js,
// and in Deno and Bun by their runners.

import { getResource } from "../../../src/backend/resources.js";
import { conv2dKernelGradientTiledPasses, convTiledShader, matmulShader } from "../../../src/backend/webgpu/shaders/index.js";
import { caseList, check, compare, gpuBackend, gpuKernel, newGraph } from "./checks.js";
import { onResource } from "./tensors.js";

export const { cases, add } = caseList();

// Values from a seed, small whole multiples of 1/64, so that float32 sums of them are nearly exact.
const values = (count, seed) => Array.from({ "length": count }, (_, k) => ((k * 7919 + seed * 104729) % 33 - 16) / 64);

add("products in the largest blocks the device takes, 8 x 8 results an invocation where it can (matmul, dense, a product of transposes), agree with the interpreter", async () => {
    await onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        // The device as the backend makes it, with "vulkan"'s 64 workgroups to keep a GPU busy:
        // with WebGPU's 256, products of these sizes take blocks of 4 x 4 (blockingOf()).
        const device = new Proxy(getResource(resource).device, {
            get(target, key) {
                if (key === "target") {
                    return { ...target.target, "parallelWorkgroups": 64 };
                }
                const value = Reflect.get(target, key, target);
                return typeof value === "function" ? value.bind(target) : value;
            }
        });
        // Sizes that are not multiples of a tile, whose tiles of 128 pad little more than tiles of 64
        // (blockSizes()).
        const [M, K, N] = [2050, 70, 2040];
        // The shader of the matmul is made of the largest blocks: of 8 x 8, sums of 8 rows and 2
        // vec4s; of 4 x 4, of 4 rows and 1.
        const node = { "op": "matmul", "attrs": {}, "inputs": [{ "shape": [M, K], "dtype": "float32" }, { "shape": [K, N], "dtype": "float32" }], "output": { "shape": [M, N], "dtype": "float32" } };
        const source = matmulShader(node, device.target).source;
        const largest = device.target.largestBlock === 8 ? "sum7_1" : "sum3_0";
        check(source.includes(largest) && !source.includes(device.target.largestBlock === 8 ? "sum8_" : "sum4_"), `blocks of ${device.target.largestBlock} x ${device.target.largestBlock}`);
        const { graph, ops } = newGraph();
        const a = ops.input("a", [M, K]);
        const b = ops.input("b", [K, N]);
        const bias = ops.input("bias", [N]);
        const at = ops.input("at", [K, M]);
        const fetches = [
            ops.reduceSum(ops.matmul(a, b), [0]),
            ops.reduceSum(ops.dense(a, b, bias, "relu"), [1]),
            ops.reduceSum(ops.matmulTransposed(at, b, [1, 0], null), [0])
        ];
        await compare(device, graph, { fetches }, {
            "a": [values(M * K, 1), [M, K]],
            "b": [values(K * N, 2), [K, N]],
            "bias": [values(N, 3), [N]],
            "at": [values(K * M, 4), [K, M]]
        }, { "backend": gpuBackend.name, "tolerance": 1e-5 });
    });
});

add("products of few columns (17 to 32) take blocks of 4 x 4 in workgroups of 8 x 32 (matmul, dense, a convolution and both its gradients, tiled and split), and agree with the interpreter", async () => {
    await onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        // The device as the backend makes it, but content with a workgroup or two: products this
        // small make too few tiles of 128 x 32 for a GPU's (blockingOf()).
        const device = new Proxy(getResource(resource).device, {
            get(target, key) {
                if (key === "target") {
                    return { ...target.target, "parallelWorkgroups": 1, "smallBlockWorkgroups": 1 };
                }
                const value = Reflect.get(target, key, target);
                return typeof value === "function" ? value.bind(target) : value;
            }
        });
        // Sizes that are no multiples of a tile of 128 x 32, nor sums of a step of 16.
        const [M, K, N] = [290, 37, 30];
        const node = { "op": "matmul", "attrs": {}, "inputs": [{ "shape": [M, K], "dtype": "float32" }, { "shape": [K, N], "dtype": "float32" }], "output": { "shape": [M, N], "dtype": "float32" } };
        check(matmulShader(node, device.target).source.includes("@workgroup_size(8, 32)"), "a matmul of 30 columns in workgroups of 8 x 32");
        // A convolution of 30 filters over 24 channels: its product [286, 216] x [216, 30], its
        // transpose's [286, 270] x [270, 24] and its kernel gradient's [216, 286] x [286, 30].
        const [batch, height, width, inChannels, outChannels] = [2, 13, 11, 24, 30];
        const convolution = { "op": "conv2d", "attrs": { "strides": [1, 1], "padding": "same", "pads": null, "dilations": [1, 1], "groups": 1 }, "inputs": [{ "shape": [batch, height, width, inChannels], "dtype": "float32" }, { "shape": [3, 3, inChannels, outChannels], "dtype": "float32" }], "output": { "shape": [batch, height, width, outChannels], "dtype": "float32" } };
        check(convTiledShader(convolution, device.target).source.includes("@workgroup_size(8, 32)"), "a convolution of 30 filters in workgroups of 8 x 32");
        const { graph, ops } = newGraph();
        const a = ops.input("a", [M, K]);
        const b = ops.input("b", [K, N]);
        const bias = ops.input("bias", [N]);
        const x = ops.input("x", [batch, height, width, inChannels]);
        const kernel = ops.input("kernel", [3, 3, inChannels, outChannels]);
        const gradient = ops.input("gradient", [batch, height, width, outChannels]);
        const fetches = [
            ops.matmul(a, b),
            ops.dense(a, b, bias, "relu"),
            ops.conv2d(x, kernel, [1, 1], "same"),
            ops.conv2dTranspose(gradient, kernel, [height, width], [1, 1], "same"),
            ops.conv2dKernelGradient(x, gradient, [3, 3], [1, 1], "same")
        ];
        const feeds = {
            "a": [values(M * K, 5), [M, K]],
            "b": [values(K * N, 6), [K, N]],
            "bias": [values(N, 7), [N]],
            "x": [values(batch * height * width * inChannels, 8), [batch, height, width, inChannels]],
            "kernel": [values(9 * inChannels * outChannels, 9), [3, 3, inChannels, outChannels]],
            "gradient": [values(batch * height * width * outChannels, 10), [batch, height, width, outChannels]]
        };
        const tiled = { "conv2d": gpuKernel("conv2d.tiled"), "conv2dTranspose": gpuKernel("conv2dTranspose.tiled"), "conv2dKernelGradient": gpuKernel("conv2dKernelGradient.tiled") };
        const split = { "matmul": gpuKernel("matmul.split"), "conv2d": gpuKernel("conv2d.split"), "conv2dTranspose": gpuKernel("conv2dTranspose.split") };
        for (const kernels of [tiled, split]) {
            await compare(device, graph, { fetches }, feeds, { "backend": gpuBackend.name, "tolerance": 1e-5, kernels });
        }
    });
});

add("products in blocks of 8 x 8 sum in two stages of a step of 8, of 8 x 4 in one (matmul of whole tiles and not, of one step and less, a batch, both layouts of each operand, dense, split; a convolution, its transpose and kernel gradient, whole and not, tiled and split), and agree with the interpreter", async () => {
    return onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        // Blocks of 8 rows where the device takes them, and on "vulkan" and "cuda" in float32 also
        // where its workgroup memory holds their tiles of float32 but not those of float64
        // (lavapipe's 32 KB). Not on "webgpu" where it keeps blocks of 4 x 4: there, that is an
        // adapter of the CPU (SwiftShader, which did not compile a shader of blocks of 8 rows in
        // minutes: webgpu/device/target.js) or one of too little workgroup memory. One workgroup
        // keeps it busy, so that products this small take them (blockingOf()).
        const real = getResource(resource).device;
        const floatTilesFit = gpuBackend.name !== "webgpu" && (real.target.sharedPerBlock ?? 0) >= 2 * 16 * 33 * 16;
        if (real.target.largestBlock !== 8 && !floatTilesFit) {
            return { "skipped": `${gpuBackend.name} takes blocks of 4 x 4 at most here` };
        }
        const device = new Proxy(real, {
            get(target, key) {
                if (key === "target") {
                    return { ...target.target, "largestBlock": 8, "parallelWorkgroups": 1, "smallBlockWorkgroups": 1 };
                }
                const value = Reflect.get(target, key, target);
                return typeof value === "function" ? value.bind(target) : value;
            }
        });
        const matmulOf = (M, K, N) => ({ "op": "matmul", "attrs": {}, "inputs": [{ "shape": [M, K], "dtype": "float32" }, { "shape": [K, N], "dtype": "float32" }], "output": { "shape": [M, N], "dtype": "float32" } });
        // [M, K, N] and the block each takes: whole tiles, without a bound checked; one step; less
        // than a step, every bound checked; 8 x 4, in one stage (stagesOf()).
        const sizes = [[256, 48, 256, "sum7_1"], [256, 8, 256, "sum7_1"], [250, 5, 250, "sum7_1"], [256, 40, 192, "sum7_0"]];
        for (const [M, K, N, block] of sizes) {
            const source = matmulShader(matmulOf(M, K, N), device.target).source;
            const square = block === "sum7_1";
            check(source.includes(block) && !source.includes(square ? "sum8_" : "sum7_1") && source.includes("var stage") === square, `${M} x ${N} over ${K}: blocks of ${square ? "8 x 8 in two stages" : "8 x 4 in one"}`);
            // In one stage, a sum that ends within a step checks its last step alone (tiled.js).
            check(square || source.includes("if (kWhole < kEnd) {") === (K % 16 !== 0), `${M} x ${N} over ${K}: its last step alone checked`);
        }
        const convolution = (x, kernel, output) => ({ "op": "conv2d", "attrs": { "strides": [1, 1], "padding": "same", "pads": null, "dilations": [1, 1], "groups": 1 }, "inputs": [{ "shape": x, "dtype": "float32" }, { "shape": kernel, "dtype": "float32" }], "output": { "shape": output, "dtype": "float32" } });
        check(convTiledShader(convolution([8, 16, 16, 64], [2, 2, 64, 128], [8, 16, 16, 128]), device.target).source.includes("var stage"), "a convolution in two stages");
        const { graph, ops } = newGraph();
        const feeds = {};
        const input = (name, shape, seed) => {
            feeds[name] = [values(shape.reduce((product, size) => product * size, 1), seed), shape];
            return ops.input(name, shape);
        };
        const fetches = [];
        sizes.forEach(([M, K, N], index) => {
            const a = input(`a${index}`, [M, K], 10 + index);
            const b = input(`b${index}`, [K, N], 20 + index);
            fetches.push(ops.matmul(a, b));
            // Each operand read across its rows (A of m, B of k next to each other in memory).
            fetches.push(ops.matmulTransposed(input(`at${index}`, [K, M], 30 + index), input(`bt${index}`, [N, K], 40 + index), [1, 0], [1, 0]));
        });
        fetches.push(ops.dense(input("da", [250, 37], 50), input("db", [37, 250], 51), input("bias", [250], 52), "relu"));
        fetches.push(ops.matmul(input("pa", [2, 250, 37], 53), input("pb", [2, 37, 250], 54)));
        // A sum long enough to split: 8 x 4 blocks in chunks.
        fetches.push(ops.matmul(input("la", [256, 3000], 55), input("lb", [3000, 192], 56)));
        // Convolutions of 2 x 2: whole, [2048, 256] x [256, 128], its transpose's [2048, 512] x [512,
        // 64], its kernel gradient's [256, 2048] x [2048, 128]; and not, of 130 filters over 585
        // positions.
        for (const [index, [batch, height, width, inChannels, outChannels]] of [[8, 16, 16, 64, 128], [3, 15, 13, 64, 130]].entries()) {
            const x = input(`x${index}`, [batch, height, width, inChannels], 60 + index);
            const kernel = input(`kernel${index}`, [2, 2, inChannels, outChannels], 70 + index);
            const gradient = input(`gradient${index}`, [batch, height, width, outChannels], 80 + index);
            fetches.push(ops.conv2d(x, kernel, [1, 1], "same"));
            fetches.push(ops.conv2dTranspose(gradient, kernel, [height, width], [1, 1], "same"));
            fetches.push(ops.conv2dKernelGradient(x, gradient, [2, 2], [1, 1], "same"));
        }
        const tiled = { "matmul": gpuKernel("matmul.tiled"), "conv2d": gpuKernel("conv2d.tiled"), "conv2dTranspose": gpuKernel("conv2dTranspose.tiled"), "conv2dKernelGradient": gpuKernel("conv2dKernelGradient.tiled") };
        const split = { "matmul": gpuKernel("matmul.split"), "conv2d": gpuKernel("conv2d.split"), "conv2dTranspose": gpuKernel("conv2dTranspose.split") };
        for (const kernels of [tiled, split]) {
            await compare(device, graph, { fetches }, feeds, { "backend": gpuBackend.name, "tolerance": 1e-5, kernels });
        }
    });
});

add("products of more than 64 tiles of columns take them in bands of 8 rows of tiles (blocks of 8 x 8 in two stages, the last band of 1 row; of 4 x 4, a band of 5 rows; B read along its columns and along its sums, A across its rows), and agree with the interpreter", async () => {
    return onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        // Blocks of 8 rows where the device can take them (as in the case above), else its own; one
        // workgroup keeps it busy, so that these products take them (blockingOf()).
        const real = getResource(resource).device;
        const eight = real.target.largestBlock === 8 || (gpuBackend.name !== "webgpu" && (real.target.sharedPerBlock ?? 0) >= 2 * 16 * 33 * 16);
        const device = new Proxy(real, {
            get(target, key) {
                if (key === "target") {
                    return { ...target.target, ...(eight ? { "largestBlock": 8 } : {}), "parallelWorkgroups": 1, "smallBlockWorkgroups": 1 };
                }
                const value = Reflect.get(target, key, target);
                return typeof value === "function" ? value.bind(target) : value;
            }
        });
        // [1100, 12] by [12, 8250]: 9 tiles of 128 rows (bands of 8 and of 1) and 65 of 128 columns
        // in blocks of 8 x 8, 18 and 129 of 64 in blocks of 4 x 4; sums shorter than two steps.
        const [M, K, N] = [1100, 12, 8250];
        const node = { "op": "matmul", "attrs": {}, "inputs": [{ "shape": [M, K], "dtype": "float32" }, { "shape": [K, N], "dtype": "float32" }], "output": { "shape": [M, N], "dtype": "float32" } };
        check(matmulShader(node, device.target).source.includes("bandM"), "the tiles in bands");
        const { graph, ops } = newGraph();
        const feeds = {
            "a": [values(M * K, 90), [M, K]],
            "b": [values(K * N, 91), [K, N]],
            "bt": [values(N * K, 92), [N, K]],
            "at": [values(40 * 300, 93), [40, 300]],
            "b40": [values(40 * N, 94), [40, N]]
        };
        const input = (name) => ops.input(name, feeds[name][1]);
        const a = input("a");
        const fetches = [
            ops.matmul(a, input("b")),
            // B read along its sums, as a vocabulary's weights are.
            ops.matmulTransposed(a, input("bt"), null, [1, 0]),
            // 300 rows: blocks of 4 x 4 (tiles of 128 rows would pad a fifth), one band of 5.
            ops.matmulTransposed(input("at"), input("b40"), [1, 0], null)
        ];
        await compare(device, graph, { fetches }, feeds, { "backend": gpuBackend.name, "tolerance": 1e-5, "kernels": { "matmul": gpuKernel("matmul.tiled") } });
    });
});

add("the convolutions' kernel gradients in blocks of 8 x 8 in two stages and of 8 x 4, split into chunks or in one pass (tiles whole and not, steps cut short, strides of 2), agree with the interpreter", async () => {
    return onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        // Blocks of 8 rows where the device takes them, and on "vulkan" and "cuda" where its
        // workgroup memory holds float32's tiles (lavapipe's 32 KB); "webgpu" splits in 4 x 4. 8
        // workgroups keep it busy, so that sums this short split (split-product.js: blocks of 8 x 8
        // where they make 8 workgroups, in chunks for 16 or in one pass from 8 tiles; of 8 x 4 where
        // they make 16); on "webgpu" 32, whose blocks of 4 x 4 take one chunk where their tiles alone
        // make as many, and three of the six in two chunks.
        const real = getResource(resource).device;
        const floatTilesFit = gpuBackend.name !== "webgpu" && (real.target.sharedPerBlock ?? 0) >= 2 * 16 * 33 * 16;
        const device = new Proxy(real, {
            get(target, key) {
                if (key === "target") {
                    return { ...target.target, ...(floatTilesFit ? { "largestBlock": 8 } : {}), "parallelWorkgroups": gpuBackend.name === "webgpu" ? 32 : 8 };
                }
                const value = Reflect.get(target, key, target);
                return typeof value === "function" ? value.bind(target) : value;
            }
        });
        // batch, height, width, channels in and out, strides, padding: 7 tiles of 8 x 8 (864 rows,
        // the last tile's checked) in two chunks; strides of 2, 256 columns, in 8 x 8 in one pass; 64
        // columns in 8 x 4 in two chunks; 2,016 rows in 8 x 4 in one pass; sums of 1,125 terms in 8 x 8
        // in two chunks and of 675 in 8 x 4 in one pass (the last step's checked).
        const geometries = [
            [4, 16, 16, 96, 128, [1, 1], "same"], [4, 33, 33, 112, 256, [2, 2], "valid"], [4, 16, 16, 128, 64, [1, 1], "same"],
            [2, 16, 16, 224, 64, [1, 1], "same"], [5, 15, 15, 96, 128, [1, 1], "same"], [3, 15, 15, 224, 64, [1, 1], "same"]
        ];
        for (const [index, [batch, height, width, inChannels, outChannels, strides, padding]] of geometries.entries()) {
            const { graph, ops } = newGraph();
            const x = ops.input("x", [batch, height, width, inChannels]);
            const result = ops.conv2d(x, ops.input("kernel", [3, 3, inChannels, outChannels]), strides, padding);
            const gradient = ops.input("gradient", result.shape);
            const kernelGradient = ops.conv2dKernelGradient(x, gradient, [3, 3], strides, padding);
            if (index === 0 && (device.target.largestSplitBlock ?? device.target.largestBlock) === 8) {
                const f32 = (shape) => ({ shape, "dtype": "float32" });
                const node = { "op": "conv2dKernelGradient", "attrs": { "size": [3, 3], strides, padding, "dilations": [1, 1], "groups": 1, "pads": null }, "inputs": [f32(x.shape), f32(gradient.shape)], "output": f32([3, 3, inChannels, outChannels]) };
                const { passes } = conv2dKernelGradientTiledPasses(node, device.target);
                check(passes.length === 2 && passes[0].source.includes("var stage"), "7 tiles of 8 x 8 in two stages, in chunks");
            }
            await compare(device, graph, { "fetches": [kernelGradient] }, {
                "x": [values(batch * height * width * inChannels, 100 + index), [batch, height, width, inChannels]],
                "gradient": [values(result.shape.reduce((product, size) => product * size, 1), 110 + index), result.shape]
            }, { "backend": gpuBackend.name, "tolerance": 1e-5, "kernels": { "conv2dKernelGradient": gpuKernel("conv2dKernelGradient.tiled") } });
        }
    });
});
