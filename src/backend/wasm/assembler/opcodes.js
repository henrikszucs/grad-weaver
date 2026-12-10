// The instruction table: every instruction the kernels use, with its opcode (from the
// WebAssembly 2.0 specification, and for SIMD the 0xfd prefix and the LEB128 of its number) and
// the immediates it takes. Only these assemble; a kernel needing another instruction adds it here,
// with a test of its encoding in tests/unit/backends/wasm-assembler.test.js.
//
// Kinds of immediates: "none"; "block" (an optional label and result, see instructions.js);
// "local", "label" and "function" (a $name or an index); "i32", "f32", "f64" (a literal);
// "memarg" (optional offset=N and align=N; `align` is the natural alignment, as log2);
// "memarg-lane" (a memarg, then a lane index below `lanes`); "lane" (a lane index below `lanes`);
// "shuffle" (16 lane indices below 32); "v128" (a lane shape and its lanes' values).

import { unsigned } from "./encode.js";

// The opcodes that close a block and separate an if's two arms.
export const END = 0x0b;
export const ELSE = 0x05;

const plain = (code, immediates = "none", more = {}) => ({ "code": [code], immediates, ...more });
const simd = (number, immediates = "none", more = {}) => ({ "code": [0xfd, ...unsigned(number)], immediates, ...more });
const memory = (code, align) => plain(code, "memarg", { align });

// Instructions numbered in a row from `first`, each without immediates.
function run(make, first, names) {
    return names.map((name, index) => [name, make(first + index)]);
}

export const INSTRUCTIONS = new Map([
    // Control.
    ["unreachable", plain(0x00)],
    ["nop", plain(0x01)],
    ["block", plain(0x02, "block")],
    ["loop", plain(0x03, "block")],
    ["if", plain(0x04, "block")],
    ["br", plain(0x0c, "label")],
    ["br_if", plain(0x0d, "label")],
    ["return", plain(0x0f)],
    ["call", plain(0x10, "function")],
    ["drop", plain(0x1a)],
    ["select", plain(0x1b)],
    // Locals.
    ["local.get", plain(0x20, "local")],
    ["local.set", plain(0x21, "local")],
    ["local.tee", plain(0x22, "local")],
    // Memory.
    ["i32.load", memory(0x28, 2)],
    ["f32.load", memory(0x2a, 2)],
    ["f64.load", memory(0x2b, 3)],
    ["i32.load8_u", memory(0x2d, 0)],
    ["i32.store", memory(0x36, 2)],
    ["f32.store", memory(0x38, 2)],
    ["f64.store", memory(0x39, 3)],
    ["i32.store8", memory(0x3a, 0)],
    ["memory.size", { "code": [0x3f, 0x00], "immediates": "none" }],
    // Constants.
    ["i32.const", plain(0x41, "i32")],
    ["f32.const", plain(0x43, "f32")],
    ["f64.const", plain(0x44, "f64")],
    // Comparisons.
    ...run(plain, 0x45, ["i32.eqz", "i32.eq", "i32.ne", "i32.lt_s", "i32.lt_u", "i32.gt_s", "i32.gt_u",
        "i32.le_s", "i32.le_u", "i32.ge_s", "i32.ge_u"]),
    ...run(plain, 0x5b, ["f32.eq", "f32.ne", "f32.lt", "f32.gt", "f32.le", "f32.ge"]),
    ...run(plain, 0x61, ["f64.eq", "f64.ne", "f64.lt", "f64.gt", "f64.le", "f64.ge"]),
    // Arithmetic.
    ...run(plain, 0x6a, ["i32.add", "i32.sub", "i32.mul", "i32.div_s", "i32.div_u", "i32.rem_s",
        "i32.rem_u", "i32.and", "i32.or", "i32.xor", "i32.shl", "i32.shr_s", "i32.shr_u"]),
    ...run(plain, 0x8b, ["f32.abs", "f32.neg"]),
    ...run(plain, 0x91, ["f32.sqrt", "f32.add", "f32.sub", "f32.mul", "f32.div", "f32.min", "f32.max"]),
    ...run(plain, 0x99, ["f64.abs", "f64.neg"]),
    ...run(plain, 0x9f, ["f64.sqrt", "f64.add", "f64.sub", "f64.mul", "f64.div", "f64.min", "f64.max"]),
    // Conversions.
    ...run(plain, 0xb2, ["f32.convert_i32_s", "f32.convert_i32_u"]),
    ["f32.demote_f64", plain(0xb6)],
    ...run(plain, 0xb7, ["f64.convert_i32_s", "f64.convert_i32_u"]),
    ["f64.promote_f32", plain(0xbb)],
    // SIMD: memory.
    ["v128.load", simd(0x00, "memarg", { "align": 4 })],
    ["v128.store", simd(0x0b, "memarg", { "align": 4 })],
    ["v128.store32_lane", simd(0x5a, "memarg-lane", { "align": 2, "lanes": 4 })],
    ["v128.store64_lane", simd(0x5b, "memarg-lane", { "align": 3, "lanes": 2 })],
    ["v128.load32_zero", simd(0x5c, "memarg", { "align": 2 })],
    ["v128.load64_zero", simd(0x5d, "memarg", { "align": 3 })],
    // SIMD: constants, shuffles and lanes.
    ["v128.const", simd(0x0c, "v128")],
    ["i8x16.shuffle", simd(0x0d, "shuffle")],
    ["i32x4.splat", simd(0x11)],
    ["f32x4.splat", simd(0x13)],
    ["f64x2.splat", simd(0x14)],
    ["i32x4.extract_lane", simd(0x1b, "lane", { "lanes": 4 })],
    ["i32x4.replace_lane", simd(0x1c, "lane", { "lanes": 4 })],
    ["f32x4.extract_lane", simd(0x1f, "lane", { "lanes": 4 })],
    ["f32x4.replace_lane", simd(0x20, "lane", { "lanes": 4 })],
    ["f64x2.extract_lane", simd(0x21, "lane", { "lanes": 2 })],
    ["f64x2.replace_lane", simd(0x22, "lane", { "lanes": 2 })],
    // SIMD: comparisons.
    ["i32x4.ne", simd(0x38)],
    ...run(simd, 0x41, ["f32x4.eq", "f32x4.ne", "f32x4.lt", "f32x4.gt", "f32x4.le", "f32x4.ge"]),
    ["f64x2.eq", simd(0x47)],
    ...run(simd, 0x49,["f64x2.lt", "f64x2.gt", "f64x2.le", "f64x2.ge"]),
    // SIMD: bitwise.
    ...run(simd, 0x4d, ["v128.not", "v128.and"]),
    ...run(simd, 0x50, ["v128.or", "v128.xor", "v128.bitselect"]),
    // SIMD: conversions.
    ...run(simd, 0x5e, ["f32x4.demote_f64x2_zero", "f64x2.promote_low_f32x4"]),
    // SIMD: rounding.
    ...run(simd, 0x67, ["f32x4.ceil", "f32x4.floor", "f32x4.trunc", "f32x4.nearest"]),
    // SIMD: arithmetic.
    ...run(simd, 0xe0, ["f32x4.abs", "f32x4.neg"]),
    ...run(simd, 0xe3, ["f32x4.sqrt", "f32x4.add", "f32x4.sub", "f32x4.mul", "f32x4.div"]),
    ...run(simd, 0xe8, ["f32x4.min", "f32x4.max"]),
    ...run(simd, 0xec, ["f64x2.abs", "f64x2.neg"]),
    ...run(simd, 0xef, ["f64x2.sqrt", "f64x2.add", "f64x2.sub", "f64x2.mul", "f64x2.div"]),
    ["f64x2.max", simd(0xf5)]
]);
