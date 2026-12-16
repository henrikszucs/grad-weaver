// Vulkan cases: the tiled products in the largest blocks of results an invocation takes: 8 x 8
// where the device's workgroup memory holds tiles of 128 (largestBlock of its target: the RTX
// 3090's; lavapipe's takes 4 x 4), for products with enough tiles (blockingOf() in
// src/backend/webgpu/shaders/tiled.js): matmul, dense and a product of transposes, of sizes that
// are not multiples of a tile, as the interpreter. The conformance sweep's products are too small
// to take them. Run in Node by tests/vulkan/vulkan-products.test.js, and on "cuda" by
// tests/cuda/cuda-products.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { matmulShader } from "../../../src/backend/webgpu/shaders/index.js";
import { caseList, check, compare, gpuBackend, newGraph } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

// Values from a seed, small whole multiples of 1/64, so that float32 sums of them are nearly exact.
const values = (count, seed) => Array.from({ "length": count }, (_, k) => ((k * 7919 + seed * 104729) % 33 - 16) / 64);

add("products in the largest blocks the device takes, 8 x 8 results an invocation where it can (matmul, dense, a product of transposes), agree with the interpreter", async () => {
    await onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        const { device } = getResource(resource);
        const [M, K, N] = [2050, 70, 2060];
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
