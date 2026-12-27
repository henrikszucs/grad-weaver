// The tiled products' two stages (src/backend/webgpu/shaders/tiled-stages.js), without a GPU: which
// products take them (blocks of 8 x 8, the convolutions' split kernel gradients too), what their shaders hold (a step of 8, one barrier a step, loads without branches, which ptxas keeps ahead of
// the sums), and that "vulkan"'s compiler and "cuda"'s PTX take them. Their values are the GPU
// cases' (tests/cases/webgpu/products.js).

import assert from "node:assert/strict";
import { test } from "node:test";
import { targetOf } from "../../../src/backend/cuda/device/target.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { conv2dKernelGradientTiledPasses, convTiledShader, matmulShader } from "../../../src/backend/webgpu/shaders/index.js";
import { splitting } from "../../../src/backend/webgpu/shaders/split-product.js";
import { stagesOf } from "../../../src/backend/webgpu/shaders/tiled-stages.js";

// An RTX 3090's target on "cuda".
const TARGET = targetOf({ "capability": [8, 6], "warpSize": 32, "sharedPerBlock": 49152, "multiprocessors": 82, "maxThreadsPerBlock": 1024 }, "9.5");
const f32 = (shape) => ({ shape, "dtype": "float32" });
// A matmul of [M, K] and [K, N], its second operand stored as [N, K] where `along` (read along its sums).
const matmul = (M, K, N, along = false) => ({ "op": "matmul", "attrs": along ? { "axesB": [1, 0] } : {}, "inputs": [f32([M, K]), f32(along ? [N, K] : [K, N])], "output": f32([M, N]) });
// The lines of a shader's loop over the steps of a tile.
const loopOf = (source) => source.slice(source.indexOf("for (var start = kBegin;"));

test("blocks of 8 x 8 take two stages, other blocks one", () => {
    assert.equal(stagesOf(8, 8), 2);
    assert.equal(stagesOf(8, 4), 1);
    assert.equal(stagesOf(4, 4), 1);
    // GPT-2's products of 8 x 8: of 768 x 3,072 (B along its columns), of its rows of 3,072 terms
    // into 768 columns (B along its sums), of 768 x 768, and its vocabulary's, along its sums or its
    // columns into 50,257 columns (in bands of rows of tiles: tiled-order.js); not a product of
    // 8 x 4, of 768 columns over sums of 64 terms (blocks.js).
    assert.match(matmulShader(matmul(4096, 768, 3072), TARGET).source, /var stage/);
    assert.match(matmulShader(matmul(4096, 3072, 768, true), TARGET).source, /var stage/);
    assert.match(matmulShader(matmul(4096, 768, 768), TARGET).source, /var stage/);
    assert.match(matmulShader(matmul(4096, 768, 50257, true), TARGET).source, /var stage/);
    assert.match(matmulShader(matmul(4096, 768, 50257), TARGET).source, /var stage/);
    assert.doesNotMatch(matmulShader(matmul(4096, 64, 768), TARGET).source, /var stage|sum7_1/);
    assert.match(matmulShader(matmul(4096, 64, 768), TARGET).source, /sum7_0/);
    // A convolution of 8 x 8 as well: 3 x 3 of 128 filters over 16 images of 56 x 56 and 64 channels.
    const convolution = { "op": "conv2d", "attrs": { "strides": [1, 1], "padding": "same", "dilations": [1, 1], "groups": 1, "pads": null }, "inputs": [f32([16, 56, 56, 64]), f32([3, 3, 64, 128])], "output": f32([16, 56, 56, 128]) };
    assert.match(convTiledShader(convolution, TARGET).source, /var stage/);
});

test("a product in two stages steps 8 along its sums with one barrier a step, and its loop's loads and stores take no branch", () => {
    for (const node of [matmul(4096, 768, 3072), matmul(4100, 2100, 3080)]) {
        const { source } = matmulShader(node, TARGET);
        // Two stages of 8 rows of tiles of 128.
        assert.match(source, /var<workgroup> tileA: array<array<vec4<f32>, 33>, 16>;/);
        const loop = loopOf(source);
        assert.match(loop, /start \+= 8u/);
        assert.equal(loop.match(/workgroupBarrier\(\)/g).length, 1, "one barrier a step");
        // The last step loads its own tiles again rather than branch around the loads: ptxas moved
        // predicated loads down past the sums.
        assert.match(loop, /let ahead = select\(start, following, following < kEnd\);/);
        assert.doesNotMatch(loop.slice(0, loop.indexOf("let kk = 0u;")), /if \(following/);
        // Each of a step's 8 rows of sums written out, 64 multiply-adds a row.
        assert.equal(loop.match(/let kk = \du;/g).length, 8);
        assert.equal(loop.match(/fma\(/g).length, 8 * 16);
    }
});

test("\"vulkan\"'s compiler and \"cuda\"'s PTX take a product in two stages, its tiles whole and not", () => {
    for (const node of [matmul(4096, 768, 3072), matmul(4100, 2100, 3080), matmul(256, 5, 250)]) {
        const made = matmulShader(node, { ...TARGET, "parallelWorkgroups": 1 });
        assert.match(made.source, /var stage/);
        const { words } = compileWgsl(made.source, TARGET);
        const { ptx } = writePtx(words, { "capability": TARGET.capability, "isa": TARGET.isa }, made.occupancy ?? null);
        assert.equal(ptx.match(/bar\.sync/g).length, 2, "the first step's barrier and one a step");
    }
});

test("the convolutions' kernel gradients take blocks of 8 x 8 in two stages where their tiles make the parallel workgroups: chunks for twice as many, one where the tiles alone make as many; 8 x 4 of 64 columns where they make twice as many; 4 x 4 where blocks of 8 rows make too few, on \"webgpu\" in one chunk where their tiles alone make its parallel workgroups", () => {
    // Its split as conv2dKernelGradientTiledPasses() asks for it on "vulkan" and "cuda": 64
    // parallel workgroups, 4 x 256 for other blocks, chunks of 512 terms or more.
    const options = { "workgroups": 1024, "shortest": 512, "largest": 8, "eights": 64, "room": 2 ** 23 };
    // DDPM's 3 x 3 of 128 channels over 64 images of 32 x 32: 9 tiles of 128 x 128 in 15 chunks
    // (135 workgroups); of 512 into 256 channels at 16 x 16, 72 tiles in one; the U-Net's of 128
    // into 64 channels at 128 x 128, 8 x 4 in as many chunks as other blocks aim at; DDPM's of 512
    // into 256 at 4 x 4, whose tiles of 8 rows in two chunks make 16 and 32 workgroups, in 4 x 4;
    // ResNet-18's of 128 channels at 4 x 4 and 256 at 2 x 2, whose tiles of 8 x 4 make 72
    // workgroups (in one stage they need 128), in 4 x 4, as EfficientNet-B0's 1 x 1 of 240 into 80
    // channels at 14 x 14 (96).
    const eights = splitting(1152, 128, 65536, 1, options);
    assert.deepEqual([eights.blocks, eights.chunks], [{ "rows": 8, "columns": 8 }, 15]);
    assert.deepEqual(splitting(4608, 256, 16384, 1, options), { "blocks": { "rows": 8, "columns": 8 }, "chunks": 1, "chunk": 16384 });
    const fewer = splitting(1152, 64, 65536, 1, options);
    assert.deepEqual([fewer.blocks, fewer.chunks], [{ "rows": 8, "columns": 4 }, 111]);
    assert.deepEqual(splitting(512, 256, 1024, 1, options).blocks, { "rows": 4, "columns": 4 });
    assert.deepEqual(splitting(1152, 128, 2048, 1, options), { "blocks": { "rows": 4, "columns": 4 }, "chunks": 4, "chunk": 512 });
    assert.deepEqual(splitting(2304, 256, 512, 1, options).blocks, { "rows": 4, "columns": 4 });
    assert.deepEqual(splitting(240, 80, 12544, 1, options).blocks, { "rows": 4, "columns": 4 });
    assert.deepEqual(splitting(128, 64, 65536, 1, options).blocks, { "rows": 8, "columns": 4 }, "tiles of 8 x 4 in chunks that make 128 workgroups");
    // The matrix products' split, which gives no `eights`, never takes 8 x 8.
    assert.deepEqual(splitting(1152, 128, 65536, 1, { "workgroups": 256, "shortest": 64, "largest": 8 }).blocks, { "rows": 8, "columns": 4 });
    // On "webgpu", whose split products take 4 x 4 at most (256 parallel workgroups), blocks of 4 x 4
    // take one chunk where their tiles alone make 256, as those of 8 x 8 do elsewhere: the U-Net's
    // 3 x 3 of 512 channels at 8 x 8, 576 tiles of 64 x 64; DDPM's of 256 channels at 16 x 16, 144
    // tiles, in chunks for 4 x 256 workgroups.
    const webgpu = { "workgroups": 1024, "shortest": 512, "largest": 4, "eights": 256, "room": 2 ** 23 };
    assert.deepEqual(splitting(4608, 512, 1024, 1, webgpu), { "blocks": { "rows": 4, "columns": 4 }, "chunks": 1, "chunk": 1024 });
    assert.deepEqual(splitting(2304, 256, 16384, 1, webgpu), { "blocks": { "rows": 4, "columns": 4 }, "chunks": 8, "chunk": 2048 });
    // The kernel's passes: in two stages, two workgroups a multiprocessor on "cuda" (ptxas told so),
    // through "vulkan"'s compiler and "cuda"'s PTX; on "webgpu", which splits in 4 x 4, as before.
    const gradient = { "op": "conv2dKernelGradient", "attrs": { "size": [3, 3], "strides": [1, 1], "padding": "same", "dilations": [1, 1], "groups": 1, "pads": null }, "inputs": [f32([64, 32, 32, 128]), f32([64, 32, 32, 128])], "output": f32([3, 3, 128, 128]) };
    const { passes } = conv2dKernelGradientTiledPasses(gradient, TARGET);
    assert.equal(passes.length, 2);
    assert.match(passes[0].source, /var stage/);
    assert.equal(passes[0].occupancy, 2);
    const { ptx } = writePtx(compileWgsl(passes[0].source, TARGET).words, { "capability": TARGET.capability, "isa": TARGET.isa }, passes[0].occupancy);
    assert.match(ptx, /\.minnctapersm 2/);
    assert.equal(ptx.match(/bar\.sync/g).length, 2, "the first step's barrier and one a step");
    assert.doesNotMatch(conv2dKernelGradientTiledPasses(gradient, { ...TARGET, "largestSplitBlock": 4 }).passes[0].source, /var stage|sum7_/);
});
