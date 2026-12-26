// The subgroup matrices of the "vulkan" backend's compiler of WGSL (src/backend/vulkan/wgsl/
// matrices.js), without a GPU: each builtin written as SPIR-V's cooperative matrices (their types
// by use and shape, bf16's encoding, loads and stores with their layouts and strides, Aligned
// through a buffer's address and not in workgroup memory, the multiply-add), the capabilities and
// extensions asked for, and the errors of a source that misuses them or of a device without them;
// Vulkan's memory model, which a module of matrices is in (shared memory NonPrivatePointer, its
// barriers making it available and visible), and GLSL450's for any other; and the compiler's own
// work on each element and conversion (SPV_NV_cooperative_matrix2).
// spirv-val checks the float16 kernels where it is on the PATH (bfloat16 needs a newer spirv-tools
// than 2025.1's). The GPU runs them in tests/cases/vulkan/matrices.js and matrix-elements.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import { Capability, CooperativeMatrixLayout, CooperativeMatrixUse, FPEncoding, MemoryAccess, MemoryModel, MemorySemantics, Op } from "../../../src/backend/vulkan/spirv/enums.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { invalidModules, spirvValSkip } from "./spirv-val.js";

// A device with matrices of both 16-bit floats, and work on their elements.
const TARGET = Object.freeze({
    "float64": true, "float16": true, "int16": true, "int8": true, "cooperativeMatrix": true, "bfloat16": true, "bfloat16Matrix": true, "matrixElements": true,
    "maxWorkgroups": 65535, "signedZeroInfNanPreserve": { "16": true, "32": true, "64": true }, "denormPreserve": { "16": true }
});

// A kernel of matrices of `type` (f16, or bf16 held as u16) that runs `body`.
const kernel = (type, body, helpers = "") => `@group(0) @binding(0) var<storage, read> a: array<${type === "f16" ? "f16" : "u16"}>;
@group(0) @binding(1) var<storage, read_write> c: array<f32>;
${helpers}
@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) lane: u32) {
${body}
}`;

// Every builtin: loads row- and column-major, both multiplies, stores of both layouts.
const everything = (type) => kernel(type, [
    `    let left = subgroupMatrixLoad<subgroup_matrix_left<${type}, 16, 16> >(&a, 0u, false, 16u);`,
    `    let right = subgroupMatrixLoad<subgroup_matrix_right<${type}, 16, 16> >(&a, 256u, true, 16u);`,
    "    var sum = subgroup_matrix_result<f32, 16, 16>(0.0);",
    "    sum = subgroupMatrixMultiplyAccumulate(left, right, sum);",
    "    let more = subgroupMatrixMultiply<subgroup_matrix_result<f32, 16, 16> >(left, right);",
    "    subgroupMatrixStore(&c, 0u, sum, false, 16u);",
    "    subgroupMatrixStore(&c, 256u, more, true, 16u);"
].join("\n"));

// The instructions of a module: [opcode, operands].
function instructions(words) {
    const found = [];
    for (let at = 5; at < words.length; at += words[at] >>> 16) {
        found.push([words[at] & 0xffff, Array.from(words.slice(at + 1, at + (words[at] >>> 16)))]);
    }
    return found;
}

// The value of each constant of a module by its id.
const constants = (found) => new Map(found.filter(([opcode]) => opcode === Op.Constant).map(([, [, id, value]]) => [id, value]));

test("each builtin is a cooperative matrix instruction: types by use and shape, loads and stores with their layouts, the multiply-adds", () => {
    const found = instructions(compileWgsl(everything("f16"), TARGET).words);
    const values = constants(found);
    const types = found.filter(([opcode]) => opcode === Op.TypeCooperativeMatrixKHR).map(([, [, , scope, rows, columns, use]]) => [values.get(scope), values.get(rows), values.get(columns), values.get(use)]);
    // Subgroup scope (3); A 16 x 16, B 16 x 16, the accumulator 16 x 16.
    assert.deepEqual(types.sort(), [[3, 16, 16, CooperativeMatrixUse.MatrixAKHR], [3, 16, 16, CooperativeMatrixUse.MatrixBKHR], [3, 16, 16, CooperativeMatrixUse.MatrixAccumulatorKHR]].sort());
    const loads = found.filter(([opcode]) => opcode === Op.CooperativeMatrixLoadKHR).map(([, [, , , layout, stride, ...memory]]) => [values.get(layout), values.get(stride), memory[0]]);
    const aligned = MemoryAccess.Aligned | MemoryAccess.NonPrivatePointer;
    assert.deepEqual(loads, [[CooperativeMatrixLayout.RowMajorKHR, 16, aligned], [CooperativeMatrixLayout.ColumnMajorKHR, 16, aligned]], "through buffer addresses, Aligned (and NonPrivatePointer)");
    const stores = found.filter(([opcode]) => opcode === Op.CooperativeMatrixStoreKHR).map(([, [, , layout]]) => values.get(layout));
    assert.deepEqual(stores, [CooperativeMatrixLayout.RowMajorKHR, CooperativeMatrixLayout.ColumnMajorKHR]);
    assert.equal(found.filter(([opcode]) => opcode === Op.CooperativeMatrixMulAddKHR).length, 2);
    const capabilities = found.filter(([opcode]) => opcode === Op.Capability).map(([, [capability]]) => capability);
    assert.ok(capabilities.includes(Capability.CooperativeMatrixKHR) && !capabilities.includes(Capability.BFloat16CooperativeMatrixKHR));
    const extensions = found.filter(([opcode]) => opcode === Op.Extension).map(([, operands]) => new TextDecoder().decode(new Uint8Array(Uint32Array.from(operands).buffer)).replace(/\0+$/, ""));
    assert.ok(extensions.includes("SPV_KHR_cooperative_matrix"));
});

test("bfloat16 matrices: a float of 16 bits encoded BFloat16KHR, read from u16 words, with bfloat16's capabilities and extension", () => {
    const found = instructions(compileWgsl(everything("bf16"), TARGET).words);
    assert.ok(found.some(([opcode, [, width, encoding]]) => opcode === Op.TypeFloat && width === 16 && encoding === FPEncoding.BFloat16KHR), "OpTypeFloat 16 BFloat16KHR");
    const capabilities = found.filter(([opcode]) => opcode === Op.Capability).map(([, [capability]]) => capability);
    for (const capability of [Capability.CooperativeMatrixKHR, Capability.BFloat16TypeKHR, Capability.BFloat16CooperativeMatrixKHR]) {
        assert.ok(capabilities.includes(capability), `capability ${capability}`);
    }
    const extensions = found.filter(([opcode]) => opcode === Op.Extension).map(([, operands]) => new TextDecoder().decode(new Uint8Array(Uint32Array.from(operands).buffer)).replace(/\0+$/, ""));
    assert.ok(extensions.includes("SPV_KHR_bfloat16"));
});

test("matrices loaded from workgroup memory are not Aligned (the operand is for buffers' addresses), but NonPrivatePointer", () => {
    const helpers = "var<workgroup> tile: array<f16, 256>;";
    const body = [
        "    tile[lane] = a[lane];",
        "    workgroupBarrier();",
        "    let left = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16> >(&tile, 0u, false, 16u);",
        "    let right = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16> >(&tile, 0u, false, 16u);",
        "    subgroupMatrixStore(&c, 0u, subgroupMatrixMultiply<subgroup_matrix_result<f32, 16, 16> >(left, right), false, 16u);"
    ].join("\n");
    const found = instructions(compileWgsl(kernel("f16", body, helpers), TARGET).words);
    const loads = found.filter(([opcode]) => opcode === Op.CooperativeMatrixLoadKHR);
    assert.deepEqual(loads.map(([, operands]) => operands.slice(5)), [[MemoryAccess.NonPrivatePointer], [MemoryAccess.NonPrivatePointer]], "NonPrivatePointer alone");
});

// The memory model, capabilities, memory operands of loads and stores, and barriers' semantics of a module.
function memoryOf(words) {
    const found = instructions(words);
    const values = constants(found);
    const [[, [, model]]] = found.filter(([opcode]) => opcode === Op.MemoryModel);
    const capabilities = found.filter(([opcode]) => opcode === Op.Capability).map(([, [capability]]) => capability);
    const accesses = found.filter(([opcode]) => opcode === Op.Load || opcode === Op.Store).map(([opcode, operands]) => operands[opcode === Op.Load ? 3 : 2] ?? 0);
    const barriers = found.filter(([opcode]) => opcode === Op.ControlBarrier).map(([, [, , semantics]]) => values.get(semantics));
    return { model, capabilities, accesses, barriers };
}

test("a module of matrices is in Vulkan's memory model, which SPV_KHR_cooperative_matrix asks for: shared memory NonPrivatePointer, barriers that make it available and visible; one without matrices in GLSL450's", () => {
    const helpers = "var<workgroup> tile: array<f16, 256>;";
    const staged = ["    tile[lane] = a[lane];", "    workgroupBarrier();", "    c[lane] = f32(tile[lane]);"];
    const matrices = memoryOf(compileWgsl(kernel("f16", [...staged, "    let left = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16> >(&tile, 0u, false, 16u);", "    let right = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16> >(&tile, 0u, false, 16u);", "    subgroupMatrixStore(&c, 0u, subgroupMatrixMultiply<subgroup_matrix_result<f32, 16, 16> >(left, right), false, 16u);"].join("\n"), helpers), TARGET).words);
    assert.equal(matrices.model, MemoryModel.Vulkan);
    assert.ok([Capability.VulkanMemoryModel, Capability.VulkanMemoryModelDeviceScope].every((capability) => matrices.capabilities.includes(capability)));
    // A buffer's accesses are Aligned, the tile's have no other operand, and the push constants'
    // and the built-ins' none (they are no invocation's to share).
    const buffers = matrices.accesses.filter((mask) => (mask & MemoryAccess.Aligned) !== 0);
    assert.ok(buffers.length === 2 && buffers.every((mask) => (mask & MemoryAccess.NonPrivatePointer) !== 0), `a buffer's load and store NonPrivatePointer: ${matrices.accesses}`);
    assert.equal(matrices.accesses.filter((mask) => mask === MemoryAccess.NonPrivatePointer).length, 2, `the tile's store and load NonPrivatePointer: ${matrices.accesses}`);
    const made = MemorySemantics.MakeAvailable | MemorySemantics.MakeVisible;
    assert.deepEqual(matrices.barriers, [MemorySemantics.AcquireRelease | MemorySemantics.WorkgroupMemory | made]);
    const plain = memoryOf(compileWgsl(kernel("f16", staged.join("\n"), helpers), TARGET).words);
    assert.equal(plain.model, MemoryModel.GLSL450);
    assert.ok(!plain.capabilities.includes(Capability.VulkanMemoryModel));
    assert.ok(plain.accesses.every((mask) => (mask & MemoryAccess.NonPrivatePointer) === 0), `${plain.accesses}`);
    assert.deepEqual(plain.barriers, [MemorySemantics.AcquireRelease | MemorySemantics.WorkgroupMemory]);
});

test("a source that misuses subgroup matrices, or a device without them, gets WgslErrors", () => {
    const load = (template, args = "&a, 0u, false, 16u") => kernel("f16", `    let m = subgroupMatrixLoad<${template}>(${args});`);
    assert.throws(() => compileWgsl(everything("f16"), { ...TARGET, "cooperativeMatrix": false }), /multiplies subgroup matrices, which this device was not opened with \(its feature "cooperativeMatrix"\)/);
    assert.throws(() => compileWgsl(everything("bf16"), { ...TARGET, "bfloat16Matrix": false }), /subgroup matrices of bf16.*"bfloat16Matrix"/);
    assert.throws(() => compileWgsl(load("f32"), TARGET), /loads a subgroup matrix T/);
    assert.throws(() => compileWgsl(load("subgroup_matrix_left<f16, 16, 16>", "&a, 0u, lane == 0u, 16u"), TARGET), /column-major must be a constant/);
    assert.throws(() => compileWgsl(kernel("f16", "    var x = a[0];\n    let m = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16> >(&x, 0u, false, 16u);"), TARGET), /from and stored into an array/);
    const mismatched = kernel("f16", [
        "    let left = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16> >(&a, 0u, false, 16u);",
        "    let right = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 16> >(&a, 0u, false, 16u);",
        "    let sum = subgroupMatrixMultiply<subgroup_matrix_result<f32, 16, 16> >(left, right);"
    ].join("\n"));
    assert.throws(() => compileWgsl(mismatched, TARGET), /is no subgroup_matrix_result/);
    const swapped = kernel("f16", [
        "    let left = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16> >(&a, 0u, false, 16u);",
        "    let sum = subgroupMatrixMultiply<subgroup_matrix_result<f32, 16, 16> >(left, left);"
    ].join("\n"));
    assert.throws(() => compileWgsl(swapped, TARGET), /takes a subgroup_matrix_right there/);
    assert.throws(() => compileWgsl(kernel("f16", "    let m = subgroup_matrix_result<f32, 16, 16>(0.0, 1.0);"), TARGET), /takes one value, which fills it/);
});

// Work on each element of sums with another matrix and a scalar, and the sums made a left matrix.
const ELEMENTS = [
    "fn scaled(row: u32, column: u32, value: f32, other: f32, by: f32) -> f32 { return select(0.0, value * other + by, row <= column); }",
    "fn larger(a: f32, b: f32) -> f32 { return max(a, b); }"
].join("\n");
const elements = (type) => kernel(type, [
    `    let left = subgroupMatrixLoad<subgroup_matrix_left<${type}, 16, 16> >(&a, 0u, false, 16u);`,
    `    let right = subgroupMatrixLoad<subgroup_matrix_right<${type}, 16, 16> >(&a, 256u, false, 16u);`,
    "    let sum = subgroupMatrixMultiply<subgroup_matrix_result<f32, 16, 16> >(left, right);",
    "    let worked = subgroupMatrixElementwise(sum, scaled, sum, 0.5);",
    `    let made = subgroupMatrixConvert<subgroup_matrix_left<${type}, 16, 16> >(worked);`,
    "    subgroupMatrixStore(&c, 0u, subgroupMatrixMultiply<subgroup_matrix_result<f32, 16, 16> >(made, right), false, 16u);",
    "    subgroupMatrixStore(&c, 256u, subgroupMatrixRowReduce(worked, larger), false, 16u);"
].join("\n"), ELEMENTS);

test("spirv-val finds the float16 matrix kernels valid for Vulkan 1.3, work on their elements too", { "skip": spirvValSkip }, () => {
    assert.deepEqual(invalidModules({ "f16": compileWgsl(everything("f16"), TARGET).words, "f16 elements": compileWgsl(elements("f16"), TARGET).words }), []);
});

test("work on each element is OpCooperativeMatrixPerElementOpNV of a function and its extras, a conversion OpFConvert to a left matrix, rows reduced by OpCooperativeMatrixReduceNV, with SPV_NV_cooperative_matrix2's capabilities; misused, or without the feature, WgslErrors", () => {
    const found = instructions(compileWgsl(elements("bf16"), TARGET).words);
    const [[, [, , matrix, fn, ...extras]]] = found.filter(([opcode]) => opcode === Op.CooperativeMatrixPerElementOpNV);
    assert.ok(found.some(([opcode, [, id]]) => opcode === Op.Function && id === fn), "a function of the module");
    assert.equal(extras.length, 2, "the other matrix and the scalar");
    assert.equal(extras[0], matrix, "the same matrix, given by its elements");
    const types = new Map(found.filter(([opcode]) => opcode === Op.TypeCooperativeMatrixKHR).map(([, [id, , , , , use]]) => [id, constants(found).get(use)]));
    const [[, [convertedType]]] = found.filter(([opcode, [type]]) => opcode === Op.FConvert && types.has(type));
    assert.equal(types.get(convertedType), CooperativeMatrixUse.MatrixAKHR, "sums converted to a left matrix");
    const capabilities = found.filter(([opcode]) => opcode === Op.Capability).map(([, [capability]]) => capability);
    assert.ok([Capability.CooperativeMatrixPerElementOperationsNV, Capability.CooperativeMatrixConversionsNV, Capability.CooperativeMatrixReductionsNV].every((capability) => capabilities.includes(capability)));
    // Rows reduced: the reduce mask's Row (1), a function of two of the component.
    const [[, [reducedType, , reduced, mask, combine]]] = found.filter(([opcode]) => opcode === Op.CooperativeMatrixReduceNV);
    assert.equal(types.get(reducedType), CooperativeMatrixUse.MatrixAccumulatorKHR);
    assert.equal(mask, 1, "by rows");
    assert.ok(found.some(([opcode, [, id]]) => opcode === Op.Function && id === combine) && reduced !== matrix);
    const extensions = found.filter(([opcode]) => opcode === Op.Extension).map(([, operands]) => new TextDecoder().decode(new Uint8Array(Uint32Array.from(operands).buffer)).replaceAll("\0", ""));
    assert.ok(extensions.includes("SPV_NV_cooperative_matrix2"));
    assert.throws(() => compileWgsl(elements("f16"), { ...TARGET, "matrixElements": false }), /works on each element of a subgroup matrix, which this device was not opened with \(its feature "matrixElements"\)/);
    const wrong = (body) => kernel("f16", ["    let sum = subgroup_matrix_result<f32, 16, 16>(1.0);", body].join("\n"), ELEMENTS);
    assert.throws(() => compileWgsl(wrong("    let m = subgroupMatrixElementwise(sum, missing);"), TARGET), /the name of a function of the module/);
    assert.throws(() => compileWgsl(wrong("    let m = subgroupMatrixElementwise(sum, scaled, 1.0);"), TARGET), /returning that component/);
    assert.throws(() => compileWgsl(wrong("    let m = subgroupMatrixRowReduce(sum, scaled);"), TARGET), /fn f\(a, b\) of m's component/);
    assert.throws(() => compileWgsl(wrong("    let m = subgroupMatrixConvert<subgroup_matrix_right<f16, 16, 16> >(sum);"), TARGET), /the subgroup_matrix_left T of 16-bit floats/);
});

test("subgroupBarrier and subgroupShuffleXor: a control barrier of the subgroup, and the non-uniform shuffle with its capabilities", () => {
    const source = [
        "@group(0) @binding(0) var<storage, read_write> c: array<f32>;",
        "var<workgroup> shared: array<f32, 64>;",
        "@compute @workgroup_size(64)",
        "fn main(@builtin(local_invocation_index) lane: u32) {",
        "    shared[lane] = f32(lane);",
        "    subgroupBarrier();",
        "    c[lane] = subgroupShuffleXor(shared[lane ^ 1u], 1u);",
        "}"
    ].join("\n");
    const found = instructions(compileWgsl(source, TARGET).words);
    const values = constants(found);
    const barriers = found.filter(([opcode]) => opcode === Op.ControlBarrier).map(([, [execution, memory]]) => [values.get(execution), values.get(memory)]);
    assert.deepEqual(barriers, [[3, 3]], "Subgroup scope (3)");
    assert.equal(found.filter(([opcode]) => opcode === Op.GroupNonUniformShuffleXor).length, 1);
    const capabilities = found.filter(([opcode]) => opcode === Op.Capability).map(([, [capability]]) => capability);
    assert.ok(capabilities.includes(Capability.GroupNonUniform) && capabilities.includes(Capability.GroupNonUniformShuffle));
    assert.throws(() => compileWgsl(source.replace("shared[lane ^ 1u], 1u", "true, 1u"), TARGET), /subgroupShuffleXor takes a number of 32 bits/);
});
