// The order of the tiled products' workgroups (src/backend/webgpu/shaders/tiled-order.js), without a
// GPU: which products take their tiles in bands of rows (more than 64 tiles of columns, a grid that
// holds each tile once), that the lines a shader works a workgroup's tile out with give each tile
// to one workgroup, the last band of fewer rows too, and that "vulkan"'s compiler and "cuda"'s PTX
// take them. Their values are the GPU cases' (tests/cases/webgpu/products.js).

import assert from "node:assert/strict";
import { test } from "node:test";
import { targetOf } from "../../../src/backend/cuda/device/target.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { matmulShader } from "../../../src/backend/webgpu/shaders/index.js";
import { bandLines, banded } from "../../../src/backend/webgpu/shaders/tiled-order.js";

// An RTX 3090's target on "cuda".
const TARGET = targetOf({ "capability": [8, 6], "warpSize": 32, "sharedPerBlock": 49152, "multiprocessors": 82, "maxThreadsPerBlock": 1024 }, "9.5");
const f32 = (shape) => ({ shape, "dtype": "float32" });
// A matmul of [M, K] and [K, N], its first operand stored as [K, M] where `aAcross`, its second as
// [N, K] where `bAlong` (read along its sums).
const matmul = (M, K, N, { aAcross = false, bAlong = false } = {}) => ({ "op": "matmul", "attrs": { ...(aAcross ? { "axesA": [1, 0] } : {}), ...(bAlong ? { "axesB": [1, 0] } : {}) }, "inputs": [f32(aAcross ? [K, M] : [M, K]), f32(bAlong ? [N, K] : [K, N])], "output": f32([M, N]) });

// The tile [m, n] that bandLines() gives the workgroup at (x, y) of the grid, worked out from the
// lines themselves in integers (BigInt, whose division is a shader's division of u32).
function tileOf(mTiles, nTiles, x, y) {
    const body = bandLines(mTiles, nTiles).map((line) => line.replace(/(\d+)u\b/g, "$1n")).join("\n");
    return new Function("group", "min", `${body}\nreturn [Number(bandM), Number(bandN)];`)({ "x": BigInt(x), "y": BigInt(y) }, (a, b) => (a < b ? a : b));
}

test("a product takes its tiles in bands of rows where its tiles of columns are more than 64 and its grid holds each once", () => {
    assert.equal(banded(32, 393, [393, 32, 1]), true);
    assert.equal(banded(6, 393, [393, 6, 1]), true);
    assert.equal(banded(32, 65, [65, 32, 1]), true);
    assert.equal(banded(32, 64, [64, 32, 1]), false);
    assert.equal(banded(1, 393, [393, 1, 1]), false);
    // A grid that the device's limit cut short takes its tiles in turns, as it did.
    assert.equal(banded(70000, 393, [393, 65535, 1]), false);
    // GPT-2's vocabulary's product (393 tiles of columns) and its weights' gradient (393, and 6 tiles
    // of rows) take bands; its other products, and the vocabulary's gradient into the last layer's
    // input (6 tiles of columns, of sums of 50,257 terms), do not.
    assert.match(matmulShader(matmul(4096, 768, 50257, { "bAlong": true }), TARGET).source, /let bandM = first \+ within % height;/);
    assert.match(matmulShader(matmul(768, 4096, 50257, { "aAcross": true }), TARGET).source, /for \(var mTile = bandM;/);
    for (const node of [matmul(4096, 768, 3072), matmul(4096, 3072, 768, { "bAlong": true }), matmul(4096, 50257, 768, { "bAlong": true })]) {
        assert.doesNotMatch(matmulShader(node, TARGET).source, /bandM/);
    }
});

test("the bands give each tile to one workgroup, the last band of fewer rows too", () => {
    for (const [mTiles, nTiles] of [[32, 393], [6, 393], [10, 65], [17, 70], [9, 100]]) {
        const seen = new Set();
        for (let y = 0; y < mTiles; y++) {
            for (let x = 0; x < nTiles; x++) {
                const [m, n] = tileOf(mTiles, nTiles, x, y);
                assert.ok(m >= 0 && m < mTiles && n >= 0 && n < nTiles, `tile [${m}, ${n}] of ${mTiles} x ${nTiles}`);
                seen.add(m * nTiles + n);
            }
        }
        assert.equal(seen.size, mTiles * nTiles, `${mTiles} x ${nTiles} tiles`);
    }
    // The workgroups that start one after another go down a band's column of 8 tiles, then the next
    // column; the last band (rows 8 and 9 of 10) holds 2.
    assert.deepEqual([0, 1, 7, 8, 9].map((x) => tileOf(10, 65, x, 0)), [[0, 0], [1, 0], [7, 0], [0, 1], [1, 1]]);
    assert.deepEqual([0, 1, 2].map((x) => tileOf(10, 65, x, 8)), [[8, 0], [9, 0], [8, 1]]);
});

test("\"vulkan\"'s compiler and \"cuda\"'s PTX take a product in bands of rows of tiles", () => {
    for (const node of [matmul(1160, 12, 8250), matmul(1160, 12, 8250, { "bAlong": true })]) {
        const made = matmulShader(node, { ...TARGET, "parallelWorkgroups": 1 });
        assert.match(made.source, /bandM/);
        const { words } = compileWgsl(made.source, TARGET);
        const { ptx } = writePtx(words, { "capability": TARGET.capability, "isa": TARGET.isa }, made.occupancy ?? null);
        assert.match(ptx, /bar\.sync/);
    }
});
