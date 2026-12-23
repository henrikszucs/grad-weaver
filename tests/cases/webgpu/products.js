// GPU cases: the tiled products in the largest blocks of results an invocation takes: 8 x 8 where
// the device's workgroup memory holds tiles of 128 (largestBlock of its target: on the RTX 3090
// "vulkan"'s and "cuda"'s, and "webgpu"'s where the adapter gives a kernel 17 KB or more and runs
// on a GPU; lavapipe's and SwiftShader's take 4 x 4), for products with enough tiles (blockingOf() in
// src/backend/webgpu/shaders/blocks.js): matmul, dense and a product of transposes, of sizes that
// are not multiples of a tile, as the interpreter, on a device as the backend makes it (with 64
// workgroups to keep it busy, as "vulkan" has it). The conformance sweep's products are too small
// to take them. Run on "webgpu" in Node by tests/gpu/webgpu-products.test.js and in a browser, on
// "vulkan" by tests/vulkan/vulkan-products.test.js, on "cuda" by tests/cuda/cuda-products.test.js,
// and in Deno and Bun by their runners.

import { getResource } from "../../../src/backend/resources.js";
import { matmulShader } from "../../../src/backend/webgpu/shaders/index.js";
import { caseList, check, compare, gpuBackend, newGraph } from "./checks.js";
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
