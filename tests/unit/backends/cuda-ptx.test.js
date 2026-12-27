// The "cuda" backend's writer of PTX from SPIR-V (src/backend/cuda/ptx/), without a GPU: the
// element-wise kernel of every op in every dtype is written as one kernel of one parameter, its
// functions inlined, its float arithmetic IEEE's; cooperative matrices as the tensor cores'
// ldmatrix and mma.sync, work on their elements in their registers; atomics and fences of PTX's
// memory model (or volatile ones before it); addresses, an index multiplied wide and a constant
// added to a signed one in the offset; and the ISA a kernel is written at. That the driver
// compiles and runs what it writes, as "vulkan" runs the SPIR-V, is the GPU cases'
// (tests/cuda/: the conformance sweep, the compiler's and the element-wise cases).

import assert from "node:assert/strict";
import { test } from "node:test";
import { isaFor, writePtx } from "../../../src/backend/cuda/ptx/index.js";
import { matrixProductPasses } from "../../../src/backend/vulkan/kernels/matrix-product.js";
import { Shader } from "../../../src/backend/vulkan/kernels/shader.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { elementwiseKernels } from "./elementwise-kernels.js";

// What a "cuda" device's kernels are made for (src/backend/cuda/device/target.js): every feature.
const TARGET = Object.freeze({
    "float64": true, "float16": true, "int16": true, "int8": true, "maxWorkgroups": 65535,
    "signedZeroInfNanPreserve": { "16": true, "32": true, "64": true }, "denormPreserve": { "16": true, "32": true, "64": true }
});
const RTX_3090 = { "capability": [8, 6], "isa": "9.5" };

test("the element-wise kernel of every op in every dtype is one PTX kernel, its push constants its parameter, its block's size told, its floats IEEE's but exp, log and division", () => {
    const kernels = Object.entries(elementwiseKernels(TARGET));
    assert.ok(kernels.length > 250, `${kernels.length} kernels`);
    for (const [label, words] of kernels) {
        const { ptx, workgroupSize, paramBytes } = writePtx(words, RTX_3090);
        assert.match(ptx, /^\.version 7\.1\n\.target sm_86\n\.address_size 64\n\n(\.global \.align 16 \.b8 fallback\[64\];\n)?\.visible \.entry main\(\.param \.align 8 \.b8 constants\[\d+\]\) \.reqntid (\d+), 1, 1\n/, label);
        assert.ok(paramBytes >= 8 && paramBytes % 8 === 0, `${label}: ${paramBytes} bytes of addresses`);
        assert.ok(workgroupSize.length === 3 && workgroupSize.reduce((product, size) => product * size, 1) <= 1024, `${label}: a block of at most 1024 threads`);
        assert.ok(ptx.includes(`.reqntid ${workgroupSize.join(", ")}\n`), `${label}: its block's size told to ptxas`);
        // Subnormal numbers are flushed by exp and log only, as NVIDIA's Vulkan driver flushes them.
        assert.doesNotMatch(ptx, /undefined|NaN|(?<!(ex2|lg2)\.approx)\.ftz|\bcall\b/, `${label}: whole, without flushing, its functions inlined`);
        // A division of f32s is div.full, within 2 ulps; every other operation rounds as IEEE 754 says.
        assert.doesNotMatch(ptx, /(add|sub|mul|div)\.f(32|64) |div\.rn\.f32/, `${label}: every float operation rounded as IEEE 754 says (.rn)`);
    }
});

test("functions are inlined where they are called, and a loop's phis are set through temporaries", () => {
    const source = [
        "fn twice(x: u32) -> u32 { return x + x; }",
        "@group(0) @binding(0) var<storage, read_write> data: array<u32>;",
        "@compute @workgroup_size(64)",
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        "    var a = data[id.x];",
        "    var b = 1u;",
        "    for (var k = 0u; k < 3u; k++) { let t = a; a = twice(b); b = t; }",
        "    data[id.x] = a + b;",
        "}"
    ].join("\n");
    const { ptx } = writePtx(compileWgsl(source, TARGET).words, RTX_3090);
    assert.doesNotMatch(ptx, /\.func|\bcall\b/, "no functions of PTX");
    assert.equal((ptx.match(/add\.u32 %r\d+, (%r\d+), \1;/g) ?? []).length, 1, "twice(), inlined once where it is called");
    assert.match(ptx, /\$L\d+:\n(    mov\.b32 %r\d+, %r\d+;\n)+/, "a block that starts by setting its phis from their temporaries");
});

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

test("a kernel is written at the oldest PTX ISA that has the GPU's target, 7.0 at least, and refused above the driver's", () => {
    assert.equal(isaFor([5, 2], "8.0"), "7.0");
    assert.equal(isaFor([7, 5], "8.0"), "7.0");
    assert.equal(isaFor([8, 6], "9.5"), "7.1");
    assert.equal(isaFor([8, 9], "8.0"), "7.8");
    assert.equal(isaFor([12, 0], "9.0"), "8.7");
    assert.throws(() => isaFor([12, 0], "8.0"), /needs ISA 8\.7, and the driver \(or the "ptx" option\) takes 8\.0 at most/);
});

test("cooperative matrices are the tensor cores' fragments: ldmatrix from shared memory (transposed where pairs cross lines), mma.sync a half, values loaded one by one elsewhere", () => {
    const target = { ...TARGET, "cooperativeMatrix": true, "bfloat16": true, "bfloat16Matrix": true, "subgroupSize": 32, Shader };
    const node = { "op": "matmul", "attrs": {}, "inputs": [{ "shape": [256, 256], "dtype": "bfloat16" }, { "shape": [256, 256], "dtype": "bfloat16" }], "output": { "shape": [256, 256], "dtype": "bfloat16" } };
    const { ptx } = writePtx(compileWgsl(matrixProductPasses(node, target).passes[0].source, target).words, RTX_3090);
    const count = (pattern) => ptx.split("\n").filter((line) => pattern.test(line)).length;
    // A tile along the sum: 2 x 16 of it, each 2 left and 4 right matrices, and 2 x 4 products of
    // two halves; A row-major as it is, B row-major transposed into its fragments.
    assert.equal(count(/ldmatrix\.sync\.aligned\.m8n8\.x4\.shared\.b16/), 4);
    assert.equal(count(/ldmatrix\.sync\.aligned\.m8n8\.x4\.trans\.shared\.b16/), 8);
    assert.equal(count(/mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.bf16\.bf16\.f32/), 32);
    assert.match(ptx, /mov\.u32 %r\d+, %laneid;/);
    // From a buffer, a matrix of float16 is loaded value by value, and a result stored so.
    const loose = [
        "@group(0) @binding(0) var<storage, read> a: array<f16>;",
        "@group(0) @binding(1) var<storage, read_write> c: array<f32>;",
        "@compute @workgroup_size(32)",
        "fn main() {",
        "    let left = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16> >(&a, 0u, true, 16u);",
        "    let right = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16> >(&a, 256u, false, 16u);",
        "    subgroupMatrixStore(&c, 0u, subgroupMatrixMultiply<subgroup_matrix_result<f32, 16, 16> >(left, right), false, 16u);",
        "}"
    ].join("\n");
    const written = writePtx(compileWgsl(loose, target).words, RTX_3090).ptx;
    assert.equal(written.split("\n").filter((line) => /ld\.global\.b16/.test(line)).length, 16, "8 values of each matrix a lane");
    assert.equal(written.split("\n").filter((line) => /st\.global\.f32/.test(line)).length, 8, "8 sums a lane");
    assert.match(written, /mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.f16\.f16\.f32/);
});

test("a subgroup's barrier is a warp's, and its shuffle shfl.sync.bfly", () => {
    const source = [
        "@group(0) @binding(0) var<storage, read_write> c: array<f32>;",
        "var<workgroup> shared: array<f32, 64>;",
        "@compute @workgroup_size(64)",
        "fn main(@builtin(local_invocation_index) lane: u32) {",
        "    shared[lane] = f32(lane);",
        "    subgroupBarrier();",
        "    workgroupBarrier();",
        "    c[lane] = subgroupShuffleXor(shared[lane ^ 1u], 1u);",
        "}"
    ].join("\n");
    const { ptx } = writePtx(compileWgsl(source, TARGET).words, RTX_3090);
    assert.match(ptx, /bar\.warp\.sync -1;[\s\S]*bar\.sync 0;/);
    assert.match(ptx, /shfl\.sync\.bfly\.b32 %f\d+, %f\d+, 1, 31, -1;/);
});

test("atomics are relaxed loads, stores and atom of the GPU's scope (or the block's), deviceFence() fence.acq_rel.gpu; before compute capability 7.0 volatile ones and membar.gl; a branch around either stays a branch", () => {
    const source = [
        "@group(0) @binding(0) var<storage, read_write> counts: array<atomic<u32>>;",
        "var<workgroup> local: atomic<i32>;",
        "@compute @workgroup_size(64)",
        "fn main(@builtin(local_invocation_index) lane: u32) {",
        "    atomicAdd(&local, 1i);",
        "    if (lane == 0u) {",
        "        atomicStore(&counts[1], atomicLoad(&counts[2]));",
        "        deviceFence();",
        "        atomicAdd(&counts[0], 1u);",
        "    }",
        "}"
    ].join("\n");
    const { words } = compileWgsl(source, { ...TARGET, "deviceFence": true });
    const { ptx } = writePtx(words, RTX_3090);
    assert.match(ptx, /atom\.relaxed\.cta\.shared\.add\.s32 %r\d+, \[[^\]]+\], 1;/);
    assert.match(ptx, /@%p\d+ bra \$L\d+;[\s\S]*ld\.relaxed\.gpu\.global\.u32 %r\d+, \[%rd\d+\+8\];\n    st\.relaxed\.gpu\.global\.u32 \[%rd\d+\+4\], %r\d+;\n    fence\.acq_rel\.gpu;\n    atom\.relaxed\.gpu\.global\.add\.u32 %r\d+, \[%rd\d+\], 1;/, "the branch kept, its atomics and fence in order");
    assert.doesNotMatch(ptx, /@!?%p\d+ (ld|st|atom|fence)/, "none under a predicate");
    const { ptx: older } = writePtx(words, { "capability": [6, 1], "isa": "9.5" });
    assert.match(older, /atom\.shared\.add\.s32[\s\S]*ld\.volatile\.global\.u32[\s\S]*st\.volatile\.global\.u32[\s\S]*membar\.gl;[\s\S]*atom\.global\.add\.u32/);
});

test("work on each element of a matrix of sums is its function inlined for each of a lane's 8 registers, sums made a left matrix 4 cvt.rn of pairs, rows reduced by shuffles across a row's 4 lanes, without shared memory", () => {
    const source = [
        "@group(0) @binding(0) var<storage, read_write> data: array<f32>;",
        "@group(0) @binding(1) var<storage, read> halves: array<u16>;",
        "fn weight(row: u32, column: u32, value: f32, other: f32, by: f32) -> f32 { return select(0.0, exp(value - by) * other, row <= column); }",
        "fn larger(a: f32, b: f32) -> f32 { return max(a, b); }",
        "@compute @workgroup_size(32)",
        "fn main(@builtin(local_invocation_index) lane: u32) {",
        "    let a = subgroupMatrixLoad<subgroup_matrix_result<f32, 16, 16> >(&data, 0u, false, 16u);",
        "    let b = subgroupMatrixLoad<subgroup_matrix_result<f32, 16, 16> >(&data, 256u, false, 16u);",
        "    let made = subgroupMatrixConvert<subgroup_matrix_left<bf16, 16, 16> >(subgroupMatrixElementwise(a, weight, b, data[512]));",
        "    let right = subgroupMatrixLoad<subgroup_matrix_right<bf16, 16, 16> >(&halves, 0u, false, 16u);",
        "    subgroupMatrixStore(&data, 768u, subgroupMatrixMultiply<subgroup_matrix_result<f32, 16, 16> >(made, right), false, 16u);",
        "    subgroupMatrixStore(&data, 1024u, subgroupMatrixRowReduce(a, larger), false, 16u);",
        "}"
    ].join("\n");
    const target = { ...TARGET, "cooperativeMatrix": true, "bfloat16": true, "bfloat16Matrix": true, "matrixElements": true };
    const { ptx } = writePtx(compileWgsl(source, target).words, RTX_3090);
    assert.equal((ptx.match(/ex2\.approx/g) ?? []).length, 8, "the function inlined for each of the 8 registers");
    const converted = ptx.match(/cvt\.rn\.bf16x2\.f32 %r\d+, %f\d+, %f\d+;/g) ?? [];
    assert.equal(converted.length, 4, "a register of two values for each pair");
    assert.match(ptx, /(cvt\.rn\.bf16x2\.f32 [^\n]+\n[\s\S]*){4}mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.bf16\.bf16\.f32 \{[^}]+\}, \{%r\d+, %r\d+, %r\d+, %r\d+\}/, "the left matrix's registers into mma.sync");
    assert.equal((ptx.match(/shfl\.sync\.bfly\.b32 %f\d+, %f\d+, [12], 31, -1;/g) ?? []).length, 4, "each of a lane's two rows, across its 4 lanes");
    assert.doesNotMatch(ptx, /\.shared|bar\.sync/, "no shared memory, no barrier");
});

test("an address multiplies an index's 32 bits wide, and of a signed index plus a constant of 0 to 2^24 takes the constant into its offset: not of an unsigned sum, which may wrap, nor of registers or a negative constant", () => {
    const source = [
        "@group(0) @binding(0) var<storage, read> input0: array<f32>;",
        "@group(0) @binding(1) var<storage, read_write> output0: array<f32>;",
        "@compute @workgroup_size(64)",
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        "    let s = i32(id.x) * 3;",
        "    let t = i32(id.y);",
        "    output0[id.x] = input0[s + 384] + input0[id.x + 384u] + input0[s + t] + input0[s + -3];",
        "}"
    ].join("\n");
    const { ptx } = writePtx(compileWgsl(source, TARGET).words, RTX_3090);
    assert.doesNotMatch(ptx, /mul\.lo\.u64/, "no product of an index widened to 64 bits");
    // s + 384: s multiplied wide, and the 1,536 bytes of 384 floats in the load's offset, its only one.
    assert.match(ptx, /add\.u32 %r\d+, (%r\d+), 384;\n(.*\n)?\s+mul\.wide\.s32 %rd\d+, \1, 4;/, "s + 384: s multiplied");
    assert.deepEqual(ptx.match(/(?<=\[%rd\d+)\+\d+(?=\])/g), ["+1536"], "the constant's bytes in the offset of that load alone");
    // Each other sum multiplied whole.
    assert.match(ptx, /add\.u32 (%r\d+), %r\d+, 384;\n(.*\n)?\s+mul\.wide\.u32 %rd\d+, \1, 4;/, "id.x + 384u: the sum multiplied");
    assert.match(ptx, /add\.u32 (%r\d+), %r\d+, %r\d+;\n(.*\n)?\s+mul\.wide\.s32 %rd\d+, \1, 4;/, "s + t: the sum multiplied");
    assert.match(ptx, /add\.u32 (%r\d+), %r\d+, -3;\n(.*\n)?\s+mul\.wide\.s32 %rd\d+, \1, 4;/, "s + -3: the sum multiplied");
});
