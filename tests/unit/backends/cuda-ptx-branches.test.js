// The "cuda" backend's writer of PTX (src/backend/cuda/ptx/), without a GPU: a kernel's small
// branches written as straight instructions under their predicates (predicate.js, speculate.js),
// what runs whatever the predicate and what under it, and the branches that stay. That the driver
// compiles and runs what it writes is the GPU cases' (tests/cuda/). The writer's other parts are
// cuda-ptx.test.js's.

import assert from "node:assert/strict";
import { test } from "node:test";
import { writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";

// What a "cuda" device's kernels are made for (src/backend/cuda/device/target.js): every feature.
const TARGET = Object.freeze({
    "float64": true, "float16": true, "int16": true, "int8": true, "maxWorkgroups": 65535,
    "signedZeroInfNanPreserve": { "16": true, "32": true, "64": true }, "denormPreserve": { "16": true, "32": true, "64": true }
});
const RTX_3090 = { "capability": [8, 6], "isa": "9.5" };

test("a small branch becomes its instructions: speculated, a load of global memory from the fallback array where its predicate fails, a store under it", () => {
    const source = [
        "@group(0) @binding(0) var<storage, read> input0: array<f32>;",
        "@group(0) @binding(1) var<storage, read_write> output0: array<f32>;",
        "var<workgroup> tile: array<f32, 64>;",
        "@compute @workgroup_size(64)",
        "fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32) {",
        "    var value = 0.0;",
        "    if (id.x < 1000u) { value = input0[id.x * 3u] * 2.0; }",
        "    tile[local] = value;",
        "    workgroupBarrier();",
        "    if (id.x % 2u == 0u) { output0[id.x] = tile[63u - local]; }",
        "}"
    ].join("\n");
    const { ptx } = writePtx(compileWgsl(source, TARGET).words, RTX_3090);
    assert.match(ptx, /\n\.global \.align 16 \.b8 fallback\[64\];\n/, "the fallback array, of the module");
    assert.equal((ptx.match(/\bbra\b/g) ?? []).length, 0, "no branches");
    assert.match(ptx, /selp\.b64 (%rd\d+), %rd\d+, %rd\d+, %p\d+;\n    ld\.global\.f32 %f\d+, \[\1\];/, "the load, unguarded, from an address chosen by the predicate");
    assert.match(ptx, /\n    mul\.rn\.f32 %f\d+, %f\d+, 0f40000000;/, "the product, speculated");
    assert.match(ptx, /@!?%p\d+ mov\.b32 %f\d+, %f\d+;/, "the variable, set under the predicate");
    assert.match(ptx, /@!?%p\d+ ld\.shared\.f32 /, "a load of shared memory, under its predicate");
    assert.match(ptx, /@!?%p\d+ st\.global\.f32 /, "the store, under its predicate");
    assert.match(ptx, /\n    bar\.sync 0;/, "the barrier, as it was");
});

test("a register that only a small branch sets is set whole by its first setter, unguarded: not kept alive from before the branch", () => {
    // A value of an if and its else, and exp's multiply then ex2, behind a bounds' check: as
    // a convolution's store finished by a batch normalization and a swish (webgpu/shaders/finish.js).
    const source = [
        "@group(0) @binding(0) var<storage, read> input0: array<f32>;",
        "@group(0) @binding(1) var<storage, read_write> output0: array<f32>;",
        "@compute @workgroup_size(64)",
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        "    if (id.x < 1000u) {",
        "        let x = input0[id.x];",
        "        var y: f32;",
        "        if (x > 1.0) { y = x * 2.0; } else { y = exp(x); }",
        "        output0[id.x] = y + 1.0;",
        "    }",
        "}"
    ].join("\n");
    const { ptx } = writePtx(compileWgsl(source, TARGET).words, RTX_3090);
    const lines = ptx.split("\n").map((line) => line.trim());
    assert.equal(lines.filter((line) => /\bbra\b/.test(line)).length, 0, "no branches");
    assert.ok(lines.some((line) => /^@!?%p\d+ st\.global\.f32 /.test(line)), "the store, under its predicate");
    const guardedSets = lines.map((line, k) => [/^@!?%p\d+ [a-z][\w.]* (%\w+),/.exec(line)?.[1], k]).filter(([reg]) => reg !== undefined);
    assert.ok(guardedSets.length > 0, "a register set under a predicate");
    for (const [reg, k] of guardedSets) {
        const named = new RegExp(`^[a-z][\\w.]* ${reg},`);
        assert.ok(lines.slice(0, k).some((line) => named.test(line)), `${reg}, set under a predicate, is set unguarded before: ${lines[k]}`);
    }
});

test("a register that only an if and its else set is set whole by the if's first setter, unguarded, where the branch around both stays a branch", () => {
    // Functions that return from an if and after it (as min, max and the division of floats
    // do), inlined behind a bounds' check whose side is too long to be written under a predicate.
    const source = [
        "@group(0) @binding(0) var<storage, read_write> data: array<f32>;",
        "fn pick(x: f32) -> f32 {",
        "    if (x > 1.0) { return x * 2.0; }",
        "    return x * 3.0;",
        "}",
        "fn least(a: f32, b: f32) -> f32 {",
        "    if (a != a) { return a; }",
        "    if (b < a) { return b; }",
        "    return a;",
        "}",
        "@compute @workgroup_size(64)",
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        "    if (id.x < 1000u) {",
        "        var x = data[id.x];",
        ...Array.from({ "length": 40 }, (_, k) => `        x = x * ${k + 2}.0 + data[id.x + ${k + 1}u];`),
        "        data[id.x] = least(pick(x), 6.0);",
        "    }",
        "}"
    ].join("\n");
    const { ptx } = writePtx(compileWgsl(source, TARGET).words, RTX_3090);
    const lines = ptx.split("\n").map((line) => line.trim());
    assert.equal(lines.filter((line) => /^@!?%p\d+ bra\b/.test(line)).length, 1, "the bounds' check, a branch");
    const guardedSets = lines.map((line, k) => [/^@!?%p\d+ (?:mov|mul)[\w.]* (%f\d+),/.exec(line)?.[1], k]).filter(([reg]) => reg !== undefined);
    assert.ok(guardedSets.length >= 2, `the else's values, under their predicates: ${guardedSets.length}`);
    for (const [reg, k] of guardedSets) {
        const named = new RegExp(`^[a-z][\\w.]* ${reg},`);
        assert.ok(lines.slice(0, k).some((line) => named.test(line)), `${reg}, set under a predicate, is set unguarded before: ${lines[k]}`);
    }
});

test("a branch around a barrier, or around more instructions than a few, stays a branch", () => {
    const source = [
        "@group(0) @binding(0) var<storage, read_write> data: array<f32>;",
        "var<workgroup> tile: array<f32, 64>;",
        "@compute @workgroup_size(64)",
        "fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32) {",
        "    if (data[0] > 0.0) { tile[local] = 1.0; workgroupBarrier(); }",
        "    var x = data[id.x];",
        "    if (x > 1.0) {",
        ...Array.from({ "length": 40 }, (_, k) => `        x = x * ${k + 2}.0 + data[id.x + ${k + 1}u];`),
        "    }",
        "    data[id.x] = x + tile[local];",
        "}"
    ].join("\n");
    const { ptx } = writePtx(compileWgsl(source, TARGET).words, RTX_3090);
    assert.match(ptx, /@!?%p\d+ bra \$\w+;\n(.*\n)*?    bar\.sync 0;/, "the barrier, behind its branch");
    assert.equal((ptx.match(/@!?%p\d+ bra\b/g) ?? []).length, 2, "the barrier's branch, and the long side's");
});
