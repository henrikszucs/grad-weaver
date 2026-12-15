// Vulkan cases: the tiled products in blocks of 8 x 8 results an invocation, which the "vulkan"
// backend's workgroup memory allows (largestBlock of its target) and which it takes for products
// with enough tiles of 128 (blockingOf() in src/backend/webgpu/shaders/tiled.js): matmul, dense
// and a product of transposes, of sizes that are not multiples of a tile, as the interpreter.
// The conformance sweep's products are too small to take them. Run in Node by
// tests/vulkan/vulkan-products.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { matmulShader } from "../../../src/backend/webgpu/shaders/index.js";
import { caseList, check, compare, newGraph } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

// Values from a seed, small whole multiples of 1/64, so that float32 sums of them are nearly exact.
const values = (count, seed) => Array.from({ "length": count }, (_, k) => ((k * 7919 + seed * 104729) % 33 - 16) / 64);

add("products of blocks of 8 x 8 results an invocation (matmul, dense, a product of transposes) agree with the interpreter", async () => {
    await onResource({ "backend": "vulkan", "options": {} }, async (resource) => {
        const { device } = getResource(resource);
        check(device.target.largestBlock === 8, `this GPU takes blocks of 8 x 8 (largestBlock ${device.target.largestBlock})`);
        const [M, K, N] = [2050, 70, 2060];
        // The shader of the matmul is made of blocks of 8 x 8: sums of 8 rows and 2 vec4s.
        const node = { "op": "matmul", "attrs": {}, "inputs": [{ "shape": [M, K], "dtype": "float32" }, { "shape": [K, N], "dtype": "float32" }], "output": { "shape": [M, N], "dtype": "float32" } };
        check(matmulShader(node, device.target).source.includes("sum7_1"), "blocks of 8 x 8");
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
        }, { "backend": "vulkan", "tolerance": 1e-5 });
    });
});
