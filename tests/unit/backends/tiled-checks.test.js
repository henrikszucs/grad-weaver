// The tiled products' bounds checks (src/backend/webgpu/shaders/tiled.js), without a GPU: each
// dimension checked only where tiles pass its end; a sum that ends within a step, in one stage,
// checked at its last step alone; and "vulkan"'s compiler and "cuda"'s PTX take them. Their values
// are the GPU cases' (tests/cases/webgpu/products.js, the sweeps of shapes drawn from a seed).

import assert from "node:assert/strict";
import { test } from "node:test";
import { targetOf } from "../../../src/backend/cuda/device/target.js";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { matmulShader, matmulSplitPasses } from "../../../src/backend/webgpu/shaders/index.js";

// An RTX 3090's target on "cuda".
const TARGET = targetOf({ "capability": [8, 6], "warpSize": 32, "sharedPerBlock": 49152, "multiprocessors": 82, "maxThreadsPerBlock": 1024 }, "9.5");
const f32 = (shape) => ({ shape, "dtype": "float32" });
// A matmul of [M, K] and [K, N], its second operand stored as [N, K] where `along` (read along its sums).
const matmul = (M, K, N, along = false) => ({ "op": "matmul", "attrs": along ? { "axesB": [1, 0] } : {}, "inputs": [f32([M, K]), f32(along ? [N, K] : [K, N])], "output": f32([M, N]) });
// How often a shader checks each dimension.
const checksOf = (source) => Object.fromEntries([["m", /m < \d+u/g], ["n", /n < \d+u/g], ["k", /k < kEnd/g]].map(([name, pattern]) => [name, (source.match(pattern) ?? []).length]));

test("a product checks each dimension only where its tiles pass its end", () => {
    // GPT-2's: whole tiles and steps; its vocabulary's 50,257 columns, read along their sums and
    // along themselves; and sizes that pass one end each.
    assert.deepEqual(checksOf(matmulShader(matmul(4096, 768, 3072), TARGET).source), { "m": 0, "n": 0, "k": 0 });
    for (const along of [true, false]) {
        const checks = checksOf(matmulShader(matmul(4096, 768, 50257, along), TARGET).source);
        assert.ok(checks.n > 0 && checks.m === 0 && checks.k === 0, `the vocabulary's, along ${along ? "its sums" : "its columns"}: ${JSON.stringify(checks)}`);
    }
    const rows = checksOf(matmulShader(matmul(4100, 768, 3072), TARGET).source);
    assert.ok(rows.m > 0 && rows.n === 0 && rows.k === 0, JSON.stringify(rows));
    const sums = checksOf(matmulShader(matmul(4096, 770, 3072), TARGET).source);
    assert.ok(sums.k > 0 && sums.m === 0 && sums.n === 0, JSON.stringify(sums));
});

test("in one stage, a sum that ends within a step loads its whole steps without checks and checks its last", () => {
    // Blocks of 8 x 4 over 40 terms (two whole steps and half of one), and of 4 x 4 over 27 (the
    // U-Net's first convolution's 3 x 3 x 3), of 5 (no whole step), of 32 (none checked).
    for (const [M, K, N] of [[4096, 40, 768], [4096, 27, 64], [4096, 5, 64], [4096, 32, 64]]) {
        const { source } = matmulShader(matmul(M, K, N), TARGET);
        assert.doesNotMatch(source, /var stage/);
        if (K % 16 === 0) {
            assert.doesNotMatch(source, /kWhole|k < kEnd/);
            continue;
        }
        assert.match(source, /let kWhole = kEnd - \(kEnd - kBegin\) % 16u;/);
        const whole = source.slice(source.indexOf("for (var start = kBegin; start < kWhole;"), source.indexOf("if (kWhole < kEnd) {"));
        const last = source.slice(source.indexOf("if (kWhole < kEnd) {"));
        assert.ok(whole.length > 0 && last.length > 0, `${M} x ${N} over ${K}: a loop of whole steps, then the last`);
        assert.doesNotMatch(whole, /k < kEnd/, "the whole steps check nothing");
        assert.match(last, /let start = kWhole;/);
        assert.ok(checksOf(last).k > 0, "the last step checks k");
    }
    // A split sum: GPT-2's vocabulary's gradient into the last layer's input, 50,257 terms in
    // chunks of whole steps, the last of which ends within a step.
    const [first] = matmulSplitPasses(matmul(4096, 50257, 768, true), TARGET).passes;
    assert.match(first.source, /let kEnd = min\(kBegin \+ 7184u, 50257u\);/);
    assert.match(first.source, /let kWhole = kEnd - \(kEnd - kBegin\) % 16u;/);
    assert.doesNotMatch(first.source.slice(first.source.indexOf("for (var start = kBegin;"), first.source.indexOf("if (kWhole < kEnd) {")), /k < kEnd/);
});

test("\"vulkan\"'s compiler and \"cuda\"'s PTX take a product whose last step alone is checked", () => {
    for (const node of [matmul(4096, 40, 768), matmul(1000, 27, 70), matmul(4096, 5, 64)]) {
        const made = matmulShader(node, TARGET);
        assert.match(made.source, /kWhole/);
        const { words } = compileWgsl(made.source, TARGET);
        const { ptx } = writePtx(words, { "capability": TARGET.capability, "isa": TARGET.isa }, made.occupancy ?? null);
        assert.equal(ptx.match(/bar\.sync/g).length, 4, "two barriers in a whole step, two in the last");
    }
});
