// The tiled products' two stages (src/backend/webgpu/shaders/tiled-stages.js), without a GPU: which
// products take them (blocks of 8 x 8, but where B streams from memory along its sums), what their
// shaders hold (a step of 8, one barrier a step, loads without branches, which ptxas keeps ahead of
// the sums), and that "vulkan"'s compiler and "cuda"'s PTX take them. Their values are the GPU
// cases' (tests/cases/webgpu/products.js).

import assert from "node:assert/strict";
import { test } from "node:test";
import { targetOf } from "../../../src/backend/cuda/device/target.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { convTiledShader, matmulShader } from "../../../src/backend/webgpu/shaders/index.js";
import { stagesOf } from "../../../src/backend/webgpu/shaders/tiled-stages.js";

// An RTX 3090's target on "cuda".
const TARGET = targetOf({ "capability": [8, 6], "warpSize": 32, "sharedPerBlock": 49152, "multiprocessors": 82, "maxThreadsPerBlock": 1024 }, "9.5");
const f32 = (shape) => ({ shape, "dtype": "float32" });
// A matmul of [M, K] and [K, N], its second operand stored as [N, K] where `along` (read along its sums).
const matmul = (M, K, N, along = false) => ({ "op": "matmul", "attrs": along ? { "axesB": [1, 0] } : {}, "inputs": [f32([M, K]), f32(along ? [N, K] : [K, N])], "output": f32([M, N]) });
// The lines of a shader's loop over the steps of a tile.
const loopOf = (source) => source.slice(source.indexOf("for (var start = kBegin;"));

test("blocks of 8 x 8 take two stages, but where B is read along its sums over more than 64 tiles of columns; other blocks take one", () => {
    assert.equal(stagesOf(8, 8, true, 393), 2);
    assert.equal(stagesOf(8, 8, false, 6), 2);
    assert.equal(stagesOf(8, 8, false, 64), 2);
    assert.equal(stagesOf(8, 8, false, 65), 1);
    assert.equal(stagesOf(8, 4, true, 12), 1);
    assert.equal(stagesOf(4, 4, true, 12), 1);
    // GPT-2's products of 8 x 8: of 768 x 3,072 (B along its columns), and of its rows of 3,072
    // terms into 768 columns (B along its sums, 6 tiles); not its vocabulary's, along its sums into
    // 50,257 columns (393 tiles), nor its products of 8 x 4.
    assert.match(matmulShader(matmul(4096, 768, 3072), TARGET).source, /var stage/);
    assert.match(matmulShader(matmul(4096, 3072, 768, true), TARGET).source, /var stage/);
    assert.doesNotMatch(matmulShader(matmul(4096, 768, 50257, true), TARGET).source, /var stage/);
    assert.match(matmulShader(matmul(4096, 768, 50257), TARGET).source, /var stage/);
    assert.doesNotMatch(matmulShader(matmul(4096, 768, 768), TARGET).source, /var stage|sum7_1/);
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
