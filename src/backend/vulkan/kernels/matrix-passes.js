// The passes of a product on the matrix units (matrix-template.js): one, or where the results' tiles
// are too few to fill the GPU and the sum is long, the sum split into chunks, a workgroup each,
// whose sums go to scratch memory in f32, and a second pass that adds them up and rounds them.

import { perElement, shaderFor } from "../../webgpu/wgsl/index.js";
import { BK, matricesPass, tileShapeOf } from "./matrix-template.js";

// A product of fewer results' tiles than FILLED is split, into parts that make 2 * FILLED tiles; a
// chunk of a split sum is 8 tiles along it at least; its sums take at most SCRATCH bytes. FILLED
// was 160 (two workgroups of each of an RTX 3090's 82 multiprocessors), measured on float32's
// products; of 16-bit ones on the matrix units, whose partial sums cost more beside their faster
// products, 80 pays (2026-12-17: ResNet-50's convolutions one at a time 12.9 ms to 11.2 on "cuda",
// 9.2 to 8.4 on "vulkan", its kernels' gradients 4.6 to 3.4; GPT-2's split weights' gradient
// 0.099 to 0.090; 40, 60 and 100 between them, none better).
const FILLED = 80;
const SHORTEST = 8 * BK;
const SCRATCH = 64 * 2 ** 20;

/**
 * The parts that a product's sum is split into ({ M, N, K, count }), where the results' tiles are
 * too few to fill the GPU and the sum is long; under 2 where it is not split.
 */
export function partsOf({ M, N, K, count }) {
    const { BM: rows, BN: columns } = tileShapeOf(N);
    const tiles = count * Math.ceil(M / rows) * Math.ceil(N / columns);
    return count === 1 && tiles < FILLED ? Math.min(Math.ceil((2 * FILLED) / tiles), Math.floor(K / SHORTEST), Math.floor(SCRATCH / (4 * M * N))) : 1;
}

/**
 * The passes of a product kernel on the matrix units (see matricesPass()), for passesKernel():
 * one, or where the results' tiles are few and the sum long (partsOf()), the split sum and the pass
 * that adds its chunks' sums up and rounds them into the result.
 */
export function matricesPasses(target, options) {
    const { dtype, M, N, K } = options;
    const parts = partsOf(options);
    // A finished product's work is done as its results are stored: in one pass.
    if (parts < 2 || options.finish) {
        return { "passes": [matricesPass(target, options)], "scratch": 0 };
    }
    const chunk = Math.ceil(K / parts / BK) * BK;
    const split = { ...matricesPass(target, { ...options, chunk }), "inputs": [0, 1], "result": false };
    const shader = shaderFor(target);
    const each = perElement(M * N, shader.maxWorkgroups, "e");
    const total = Math.ceil(K / chunk);
    const lines = [
        "@group(0) @binding(0) var<storage, read> sums: array<f32>;",
        `@group(0) @binding(1) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`,
        "",
        ...each.lines,
        "    var sum = 0.0;",
        `    for (var p = 0u; p < ${total}u; p++) {`,
        `        sum += sums[p * ${M * N}u + e];`,
        "    }",
        `    output0[e] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    const added = { "source": shader.source(lines), "workgroups": each.workgroups, "count": M * N, "inputs": [], "result": true };
    return { "passes": [split, added], "scratch": total * M * N * 4 };
}
