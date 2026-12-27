// The target of a "webgpu" device (src/backend/webgpu/device/target.js), as an adapter's limits and
// features give it, and the blocks of results its products take (src/backend/webgpu/shaders/
// blocks.js, products.js), without a GPU: blocks of 8 rows where the workgroup memory holds tiles
// of 128 (Direct3D 12's 32 KB, not WebGPU's default 16 KB), over short sums only where they make
// four times the parallel workgroups; blocks of 4 x 4 down to 64 workgroups, which a smaller block
// (of no vec4s) took three times as long to beat; a split product's passes in 4 x 4; and blocks of
// 8 only where their tiles pad at most 5% more than tiles of 64 would. The sizes are
// the zoo's networks' (docs/plans/done/2026-12-22-webgpu-speed.md, step 4). An adapter that runs on the
// CPU (SwiftShader, which did not compile a shader of 8 rows in five minutes) keeps 4 x 4.

import assert from "node:assert/strict";
import { test } from "node:test";
import { isSoftware, targetOf } from "../../../src/backend/webgpu/device/target.js";
import { blockingOf, blockSizes } from "../../../src/backend/webgpu/shaders/blocks.js";
import { matmulSplitPasses, matmulSplitPays } from "../../../src/backend/webgpu/shaders/index.js";
import { splitting } from "../../../src/backend/webgpu/shaders/split-product.js";

// A GPUDevice's limits with `storage` bytes of workgroup memory: 32 KB as Direct3D 12 gives them (the
// RTX 3090's, in Chromium and in Dawn), 16 KB as WebGPU does by default.
const gpuOf = (storage) => ({ "limits": { "maxComputeWorkgroupsPerDimension": 65535, "maxComputeWorkgroupStorageSize": storage } });
const FEATURES = new Set(["shader-f16", "subgroups"]);
const f32 = (shape) => ({ shape, "dtype": "float32" });

// The block a target's tiled product of M x K x N takes, as products.js asks blockingOf() for it.
const blocksOf = (target, M, K, N) => blockingOf(M, N, 1, target.parallelWorkgroups, target.largestBlock, K, target.smallBlockWorkgroups);

test("a device whose workgroup memory holds tiles of 128 takes blocks of 8 rows: of 8 x 8 over sums of 128 terms or more where they make its parallel workgroups, of 8 x 4 over sums shorter than 2,048 terms only where they make four times as many", () => {
    const large = targetOf(gpuOf(32768), FEATURES, 32);
    const small = targetOf(gpuOf(16384), FEATURES, 32);
    assert.equal(large.largestBlock, 8);
    assert.equal(small.largestBlock, 4);
    // GPT-2's head, 2,048 x 768 x 50,257: 6,288 tiles of 8 x 8, 15% faster than in 4 x 4.
    assert.deepEqual(blocksOf(large, 2048, 768, 50257), { "rows": 8, "columns": 8 });
    assert.deepEqual(blocksOf(small, 2048, 768, 50257), { "rows": 4, "columns": 4 });
    // BERT-base's first feed-forward layer, 4,096 x 768 x 3,072: 768 tiles of 8 x 8, which sum in
    // two stages, enough over a sum of 768 terms (the step on Dawn as fast as in 8 x 4).
    assert.deepEqual(blocksOf(large, 4096, 768, 3072), { "rows": 8, "columns": 8 });
    // DeiT-tiny's queries, keys and values, 25,216 x 192 x 576: tiles of 128 columns would pad its
    // 576 columns to 640, 11% more than tiles of 64 (blockSizes(), WASTE), so 1,773 of 8 x 4.
    assert.deepEqual(blocksOf(large, 25216, 192, 576), { "rows": 8, "columns": 4 });
    // DeiT-tiny's second feed-forward layer, 25,216 x 768 x 192: 591 tiles of 8 x 4, too few.
    assert.deepEqual(blocksOf(large, 25216, 768, 192), { "rows": 4, "columns": 4 });
});

test("blocks of 8 x 8, which sum in two stages, need as many tiles as the parallel workgroups over sums of 128 terms or more, four times as many over shorter ones", () => {
    // "vulkan"'s and "cuda"'s 64 parallel workgroups: the U-Net's 3 x 3 convolutions of 128
    // filters on images of 32 x 32, 16,384 x 128 x 1,152, 128 tiles (in 8 x 4 before; 15 to 17%
    // less time in 8 x 8); its and DDPM's of 4,096 x 256, 64 tiles (in 4 x 4 before; 21 to 28%
    // less); GPT-2's products of 768 x 768, 192 tiles.
    assert.deepEqual(blockingOf(16384, 128, 1, 64, 8, 1152), { "rows": 8, "columns": 8 });
    assert.deepEqual(blockingOf(4096, 256, 1, 64, 8, 1152), { "rows": 8, "columns": 8 });
    assert.deepEqual(blockingOf(4096, 768, 1, 64, 8, 768), { "rows": 8, "columns": 8 });
    // From 128 terms; fewer than 64 tiles take smaller blocks.
    assert.deepEqual(blockingOf(4096, 256, 1, 64, 8, 128), { "rows": 8, "columns": 8 });
    assert.deepEqual(blockingOf(2048, 256, 1, 64, 8, 1152), { "rows": 4, "columns": 4 });
    // Shorter sums: ResNet-50's classifier's weights' gradient, 2,048 x 1,000 x 16 (17% slower in
    // 8 x 8 on "vulkan"), keeps 8 x 4; EfficientNet-B0's, 1,280 x 1,000 x 64, keeps 4 x 4.
    assert.deepEqual(blockingOf(2048, 1000, 1, 64, 8, 16), { "rows": 8, "columns": 4 });
    assert.deepEqual(blockingOf(4096, 256, 1, 64, 8, 127), { "rows": 4, "columns": 4 });
    assert.deepEqual(blockingOf(1280, 1000, 1, 64, 8, 64), { "rows": 4, "columns": 4 });
    // Blocks of 8 x 4 (of 64 to 127 columns, which 8 x 8 do not take), in one stage, keep four
    // times as many below 2,048 terms.
    assert.deepEqual(blockingOf(32768, 64, 1, 64, 8, 1152), { "rows": 8, "columns": 4 });
    assert.deepEqual(blockingOf(16384, 64, 1, 64, 8, 1152), { "rows": 4, "columns": 4 });
    assert.deepEqual(blockingOf(16384, 64, 1, 64, 8, 2048), { "rows": 8, "columns": 4 });
});

test("an adapter that runs on the CPU, as its info says, keeps blocks of 4 x 4 whatever its workgroup memory", () => {
    // The adapters' info as Chromium and Dawn give it: SwiftShader's in Chromium (32 KB of workgroup
    // memory), Mesa's lavapipe through Dawn's Vulkan, Microsoft's WARP through Direct3D 12.
    const software = [
        { "vendor": "google", "architecture": "swiftshader", "device": "", "description": "" },
        { "vendor": "mesa", "architecture": "", "device": "llvmpipe (LLVM 15.0.7, 256 bits)", "description": "" },
        { "vendor": "microsoft", "architecture": "", "device": "", "description": "Microsoft Basic Render Driver" },
        { "vendor": "", "architecture": "", "device": "", "description": "", "isFallbackAdapter": true }
    ];
    for (const info of software) {
        assert.ok(isSoftware(info), JSON.stringify(info));
    }
    for (const info of [{ "vendor": "nvidia", "architecture": "ampere", "device": "", "description": "" }, { "vendor": "intel", "architecture": "xe-lpg", "device": "", "description": "" }, undefined]) {
        assert.ok(!isSoftware(info), JSON.stringify(info));
    }
    const target = targetOf(gpuOf(32768), FEATURES, 4, true);
    assert.equal(target.largestBlock, 4);
    assert.deepEqual(blocksOf(target, 2048, 768, 50257), { "rows": 4, "columns": 4 });
    assert.equal(targetOf(gpuOf(32768), FEATURES, 32, false).largestBlock, 8);
});

test("blocks of 4 x 4 make as few as 64 workgroups before they shrink, where the device's target says so", () => {
    const target = targetOf(gpuOf(32768), FEATURES, 32);
    assert.equal(target.parallelWorkgroups, 256);
    assert.equal(target.smallBlockWorkgroups, 64);
    // The translator's projections, 2,048 x 256 x 256: 128 tiles of 4 x 4, three times as fast as
    // the 256 tiles of 2 x 4 that 256 workgroups took.
    assert.deepEqual(blocksOf(target, 2048, 256, 256), { "rows": 4, "columns": 4 });
    // Without smallBlockWorkgroups ("vulkan"'s and "cuda"'s targets, whose parallelWorkgroups are
    // 64), the blocks aim at the parallel workgroups as they did.
    assert.deepEqual(blockingOf(2048, 256, 1, 256, 8, 256), { "rows": 2, "columns": 4 });
    // Fewer than 64 tiles of 4 x 4 (here 16): smaller blocks, which aim at the parallel workgroups as
    // they did, a graph network's products of 16 columns too.
    assert.deepEqual(blocksOf(target, 256, 256, 256), { "rows": 1, "columns": 1 });
    assert.deepEqual(blocksOf(target, 2708, 1433, 16), blockingOf(2708, 16, 1, 256, 8, 1433));
    assert.deepEqual(blocksOf(target, 2708, 1433, 16), { "rows": 1, "columns": 1 });
});

test("a split product's passes keep blocks of 4 x 4 on \"webgpu\", where those of 8 x 4 took up to half as long again", () => {
    const target = targetOf(gpuOf(32768), FEATURES, 32);
    assert.equal(target.largestSplitBlock, 4);
    // DeiT-tiny's gradient of its second feed-forward layer's weights: x^T g, sums of 25,216 terms
    // into 768 x 192.
    const node = { "op": "matmulTransposed", "attrs": { "axesA": [1, 0], "axesB": null }, "inputs": [f32([25216, 768]), f32([25216, 192])], "output": f32([768, 192]) };
    assert.ok(matmulSplitPays(node, target));
    const source = (each) => matmulSplitPasses(node, each).passes.map((pass) => pass.source).join("\n");
    // As a device of blocks of 4 at most splits it; a target without largestSplitBlock ("vulkan"'s)
    // takes its largestBlock there too.
    assert.equal(source(target), source({ ...target, "largestBlock": 4 }));
    assert.notEqual(source({ ...target, "largestSplitBlock": undefined }), source(target));
});

test("blocks of 8 rows or columns only where their tiles of 128 pad at most 5% more than tiles of 64: DeiT-tiny's outputs of 192 columns in 8 x 4, its weights' gradients of 192 rows in 4 x 4", () => {
    // Its projections, 25,216 x 192 x 192: two tiles of 128 for each 192 columns, 0.170 ms a
    // product in 8 x 8 on "vulkan", 0.117 in 8 x 4; its feed-forward layer's 768 columns, six
    // tiles of 128, keep 8 x 8.
    assert.deepEqual(blockingOf(25216, 192, 1, 64, 8, 192), { "rows": 8, "columns": 4 });
    assert.deepEqual(blockingOf(25216, 768, 1, 64, 8, 192), { "rows": 8, "columns": 8 });
    // Its weights' gradients, split along sums of 25,216 terms: 192 rows in 4 x 4, 768 in 8 x 4.
    const options = { "workgroups": 256, "shortest": 256, "largest": 8 };
    assert.deepEqual(splitting(192, 768, 25216, 1, options).blocks, { "rows": 4, "columns": 4 });
    assert.deepEqual(splitting(768, 192, 25216, 1, options).blocks, { "rows": 8, "columns": 4 });
    // Where tiles of 64 pad as much (80 columns: 128 either way), the block of 8 rows stays; 2,050 x
    // 2,060 pads 6% more in tiles of 128 x 128 (8 x 8), 3% in 128 x 64 (8 x 4); 2,050 x 2,040 3% in 8 x 8.
    assert.deepEqual(blockSizes(4096, 80, 8)[0], { "rows": 8, "columns": 4 });
    assert.deepEqual(blockSizes(2050, 2060, 8)[0], { "rows": 8, "columns": 4 });
    assert.deepEqual(blockSizes(2050, 2040, 8)[0], { "rows": 8, "columns": 8 });
});
