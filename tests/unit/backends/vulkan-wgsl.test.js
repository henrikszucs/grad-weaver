// The "vulkan" backend's compiler of WGSL into SPIR-V (src/backend/vulkan/wgsl/) and its kernels'
// WGSL (src/backend/vulkan/kernels/), without a GPU: the lexer's literals, the parser's trees,
// constants folded with WGSL's rules, every helper of WebGPU's and of the float64 math compiled,
// the element-wise emitter's kernel of every op in many dtypes compiled, the capabilities and
// float controls asked for (and float arithmetic kept unfused), and the errors a source gets (checked by spirv-val too where it is
// on the PATH). The GPU runs them in tests/vulkan/.

import assert from "node:assert/strict";
import { test } from "node:test";
import "../../../src/index.js";
import { groupOfOne } from "../../../src/backend/gpu/elementwise.js";
import { createBuilder } from "../../../src/core/graph/builder.js";
import { Graph } from "../../../src/core/graph/graph.js";
import { canEmit, elementwiseOps, elementwiseShader } from "../../../src/backend/vulkan/kernels/elementwise.js";
import { MATH64 } from "../../../src/backend/vulkan/kernels/math64.js";
import { Shader } from "../../../src/backend/vulkan/kernels/shader.js";
import { piBits, TWO_OVER_PI_WORDS } from "../../../src/backend/vulkan/kernels/trig64.js";
import { Capability, Decoration, ExecutionMode, MAGIC, Op } from "../../../src/backend/vulkan/spirv/enums.js";
import { foldBinary, convertConstant } from "../../../src/backend/vulkan/wgsl/constants.js";
import { compileWgsl, WgslError } from "../../../src/backend/vulkan/wgsl/index.js";
import { tokenize } from "../../../src/backend/vulkan/wgsl/lexer.js";
import { parse } from "../../../src/backend/vulkan/wgsl/parser.js";
import { I32, scalar, U32 } from "../../../src/backend/vulkan/wgsl/types.js";
import { MAX_F32, MIN_F32, QUANTIZE_F32, RELU_F32, SIGMOID_F32, TANH_F32, WRAP_TO_U32 } from "../../../src/backend/webgpu/wgsl/functions.js";
import { MATH } from "../../../src/backend/webgpu/wgsl/math.js";
import { invalidModules, spirvValSkip } from "./spirv-val.js";

// A device with every optional feature and every float control.
const TARGET = Object.freeze({
    "float64": true, "float16": true, "int16": true, "int8": true, "maxWorkgroups": 65535,
    "signedZeroInfNanPreserve": { "16": true, "32": true, "64": true }, "denormPreserve": { "16": true }
});

// A kernel of one f32 binding that calls `call` (of x) with `helpers` before it.
const kernel = (helpers, call, type = "f32") => `${helpers}
@group(0) @binding(0) var<storage, read_write> data: array<${type}>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let x = data[id.x];
    data[id.x] = ${call};
}`;

// The instructions of a module: [opcode, operands].
function instructions(words) {
    const found = [];
    for (let at = 5; at < words.length; at += words[at] >>> 16) {
        found.push([words[at] & 0xffff, Array.from(words.slice(at + 1, at + (words[at] >>> 16)))]);
    }
    return found;
}

test("the lexer reads WGSL's literals: suffixes, hexadecimal, abstract integers exactly, and keeps lines", () => {
    const tokens = tokenize("let a = 0x7fc00000u + 1i; // comment\n/* block\n */ 2.5e-3f 1.5h 9007199254740993 3.25");
    const numbers = tokens.filter((token) => token.kind === "number").map(({ value, type }) => [value, type]);
    assert.deepEqual(numbers, [[0x7fc00000, "u32"], [1, "i32"], [0.0025, "f32"], [1.5, "f16"], [9007199254740993n, "abstract-int"], [3.25, "abstract-float"]]);
    assert.equal(tokens.find((token) => token.value === 0.0025).line, 3);
    assert.throws(() => tokenize("4294967296u"), /out of the range of u32/);
    assert.throws(() => tokenize("let a = $;"), /Unexpected character "\$"\. \(line 1\)/);
});

test("the parser reads declarations, statements and template lists that close together", () => {
    const [table, fn] = parse("var<private> t: array<array<f32, 4>, 2>;\nfn f(a: u32) -> u32 { var s = 0u; for (var k = 0u; k < a; k++) { s += k; } switch a { case 1u, 2u: { s = 1u; } default: { } } loop { break; continuing { break if s > 1u; } } return s; }");
    assert.equal(table.kind, "var");
    assert.equal(table.space, "private");
    assert.deepEqual([table.type.name, table.type.template[0].name], ["array", "array"]);
    assert.deepEqual(fn.body.map((statement) => statement.kind), ["var", "for", "switch", "loop", "return"]);
    assert.deepEqual(fn.body[2].clauses.map((clause) => clause.selectors.length), [2, 1]);
    assert.equal(fn.body[3].breakIf.kind, "binary");
    assert.throws(() => parse("fn f() { let = 1; }"), /Expected a name.*line 1/);
});

test("constants fold with WGSL's rules: integers wrap, divisions by 0 give the dividend, shifts count modulo the width", () => {
    const fold = (op, a, b, type) => foldBinary(op, { type, "constant": a }, { type, "constant": b }).constant;
    assert.equal(fold("+", 2 ** 31 - 1, 1, I32), -(2 ** 31));
    assert.equal(fold("*", 65536, 65536, U32), 0);
    assert.equal(fold("/", 7, 0, I32), 7);
    assert.equal(fold("%", 7, 0, I32), 0);
    assert.equal(fold("/", -(2 ** 31), -1, I32), -(2 ** 31));
    assert.equal(fold("%", -7, 3, I32), -1);
    assert.equal(fold("<<", 1, 33, U32), 2);
    assert.equal(fold("+", 0.1, 0.2, scalar("f32")), Math.fround(Math.fround(0.1) + Math.fround(0.2)));
    assert.equal(convertConstant({ "type": scalar("abstract-int"), "constant": 2n ** 40n }, scalar("u64")).constant, 2n ** 40n);
    assert.throws(() => convertConstant({ "type": scalar("abstract-int"), "constant": 2n ** 32n }, U32), /out of the range of u32/);
    assert.equal(convertConstant({ "type": scalar("f32"), "constant": 3e9 }, I32, true).constant, 2 ** 31 - 1);
});

test("every helper of WebGPU's and of the float64 math compiles; a kernel asks for the capabilities and float controls of the widths it uses", () => {
    const helpers = {
        ...Object.fromEntries(Object.entries(MATH).map(([name, source]) => [name, kernel(source, { "modI32": "f32(modI32(i32(x), 3i))", "divF32": "divF32(x, 2.0)", "powF32": "powF32(x, 2.0)", "modF32": "modF32(x, 2.0)", "trigF32": "trigF32(x, false)" }[name] ?? `${name}(x)`)])),
        "maxF32": kernel(MAX_F32, "maxF32(x, 1.0)"), "minF32": kernel(MIN_F32, "minF32(x, 1.0)"), "reluF32": kernel(RELU_F32, "reluF32(x)"),
        "sigmoidF32": kernel(SIGMOID_F32, "sigmoidF32(x)"), "tanhF32": kernel(TANH_F32, "tanhF32(x)"), "quantizeF32": kernel(QUANTIZE_F32, "quantizeF32(x, -8.0, 7.0)"),
        "wrapToU32": kernel(WRAP_TO_U32, "f32(wrapToU32(x))")
    };
    const shader = new Shader(TARGET);
    Object.keys(MATH64).forEach((name) => shader.math64(name));
    helpers.math64 = kernel(shader.source([]), "expF64(trigF64(powF64(x, 2.0), true)) + logF64(x) + erfF64(x) + log1pF64(x) + expm1F64(x) + tanhF64(x) + sigmoidF64(x) + modF64(x, 3.0) + maxF64(x, 1.0) + minF64(x, 1.0) + reluF64(x) + quantizeF64(x, -8.0, 7.0) + f64(wrapF64ToU32(x)) + f32ToF64(f32(x)) + f64(f64ToF32Saturated(x))", "f64");
    const modules = Object.fromEntries(Object.entries(helpers).map(([name, source]) => [name, compileWgsl(source, TARGET).words]));
    for (const [name, words] of Object.entries(modules)) {
        assert.equal(words[0], MAGIC, name);
    }
    const capabilities = (words) => instructions(words).filter(([opcode]) => opcode === Op.Capability).map(([, [capability]]) => capability);
    const modes = (words) => instructions(words).filter(([opcode]) => opcode === Op.ExecutionMode).map(([, [, mode, ...literals]]) => [mode, ...literals]);
    assert.ok(capabilities(modules.math64).includes(Capability.Float64), "f64 asks for Float64");
    assert.ok(!capabilities(modules.expF32).includes(Capability.Float64), "f32 alone does not");
    // Not RoundingModeRTE, which made NVIDIA's divisions slow: float arithmetic is not fused instead.
    assert.deepEqual(modes(modules.expF32), [[ExecutionMode.LocalSize, 64, 1, 1], [ExecutionMode.SignedZeroInfNanPreserve, 32]]);
    const noContraction = instructions(modules.modF32).filter(([opcode, [, decoration]]) => opcode === Op.Decorate && decoration === Decoration.NoContraction);
    assert.ok(noContraction.length > 0, "float additions, subtractions and products are not fused");
    assert.ok(modes(modules.math64).some(([mode, width]) => mode === ExecutionMode.SignedZeroInfNanPreserve && width === 64), "and keeps NaN of f64");
    // A signed remainder is a - (a / b) b: NVIDIA's driver calculates OpSRem as unsigned.
    assert.ok(!instructions(modules.modI32).some(([opcode]) => opcode === Op.SRem || opcode === Op.SMod), "no OpSRem");
});

// The node an op makes of an input of `dtype` (and float32 where it takes two), as a kernel's
// node has it; null where the op does not take the dtype.
function nodeOf(op, dtype) {
    const graph = new Graph();
    const ops = createBuilder(graph);
    const x = ops.input("x", [2, 3], dtype);
    const calls = {
        "select": () => ops.select(ops.input("c", [2, 3], "bool"), x, x),
        "cast": () => ops.cast(x, "int16"),
        "quantize": () => ops.quantize(x, ops.input("scale", [1], "float32"), "int8")
    };
    try {
        if (calls[op]) {
            calls[op]();
        } else if (["logicalAnd", "logicalOr"].includes(op)) {
            ops[op](x, x);
        } else {
            ops[op](...(ops[op].length >= 2 ? [x, ops.input("y", [2, 3], "float32")] : [x]));
        }
    } catch {
        return null;
    }
    const node = graph.nodes.at(-1);
    const value = ({ shape, dtype: each }) => ({ shape, "dtype": each });
    return { "inputs": node.inputs.map(value), "output": value(node.outputs[0]), "attrs": node.attrs };
}

// The element-wise emitter's kernel of every op in every dtype the device calculates, compiled:
// { "op of dtype": words }.
function elementwiseKernels() {
    const dtypes = ["float32", "float64", "float16", "bfloat16", "fp8_e4m3", "int8", "uint8", "int16", "uint16", "int32", "uint32", "bool", "int4", "uint3"];
    const kernels = {};
    for (const op of elementwiseOps()) {
        for (const dtype of dtypes) {
            const node = nodeOf(op, dtype);
            if (node === null) {
                continue;
            }
            const { group, values, shapes } = groupOfOne(op, node);
            if (canEmit(group.members[0], { values })) {
                kernels[`${op} of ${dtype}`] = compileWgsl(elementwiseShader(group, values, shapes, TARGET).source, TARGET).words;
            }
        }
    }
    return kernels;
}

test("the element-wise emitter's kernel of every op compiles in every dtype the device calculates", () => {
    const kernels = elementwiseKernels();
    for (const [label, words] of Object.entries(kernels)) {
        assert.equal(words[0], MAGIC, label);
    }
    assert.ok(Object.keys(kernels).length > 250, `${Object.keys(kernels).length} kernels compiled`);
});

test("a source gets WgslErrors with lines: unknown names, a missing entry point, f64 on a device without it, GLSL's exp of f64", () => {
    assert.throws(() => compileWgsl(kernel("", "y"), TARGET), /Unknown name y.*line 6/);
    assert.throws(() => compileWgsl("fn f() {}", TARGET), (error) => error instanceof WgslError && /no @compute function/.test(error.message));
    assert.throws(() => compileWgsl(kernel("", "x * 2.0", "f64"), { ...TARGET, "float64": false }), /calculates in f64, which this device was not opened with/);
    assert.throws(() => compileWgsl(kernel("", "exp(x)", "f64"), TARGET), /exp\(\) has no f64 version/);
    assert.throws(() => compileWgsl(kernel("", "x + 1u"), TARGET), /do not meet/);
    const { pushBytes, workgroupSize } = compileWgsl(kernel("", "x"), TARGET);
    assert.deepEqual([pushBytes, workgroupSize], [8, [64, 1, 1]], "8 bytes of push constants a binding");
});

test("2/pi and pi for the reduction of float64's sines: from Machin's formula, as gpu/trig.js and Math.PI have them", () => {
    const hex = TWO_OVER_PI_WORDS.slice(2).map((word) => word.toString(16).padStart(8, "0")).join("").toUpperCase();
    assert.ok(hex.startsWith("A2F9836E4E441529FC2757D1F534DDC0DB6295993C439041FE5163ABDEBBC561B7"), "2/pi's first 264 bits");
    assert.deepEqual(TWO_OVER_PI_WORDS.slice(0, 2), [0, 0], "64 zero bits before");
    assert.equal(Number(piBits(60)) / 2 ** 60, Math.PI);
});

test("spirv-val finds the compiled kernels valid for Vulkan 1.3: the helpers, and the element-wise kernel of every op in every dtype", { "skip": spirvValSkip }, () => {
    const shader = new Shader(TARGET);
    Object.keys(MATH64).forEach((name) => shader.math64(name));
    const modules = {
        "math": compileWgsl(kernel(Object.values(MATH).join("\n"), "expF32(x) + powF32(x, 2.0) + trigF32(x, true) + erfF32(x) + modF32(x, 3.0) + f32(modI32(i32(x), 3i))"), TARGET).words,
        "math64": compileWgsl(kernel(shader.source([]), "expF64(trigF64(powF64(x, 2.0), true)) + erfF64(x) + modF64(x, 3.0) + tanhF64(x)", "f64"), TARGET).words,
        ...elementwiseKernels()
    };
    assert.deepEqual(invalidModules(modules), []);
});
