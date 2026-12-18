// Narrow (packed) dtypes: FP4, FP8, bfloat16, 4-bit integers and codebooks.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { castValues, getDType, hasDType, promote } from "../../../src/core/dtype/index.js";
import { buildDecomposition } from "../../../src/core/graph/decomposition.js";
import { floatCodec, minifloatTable, tableCodec } from "../../../src/core/packed/index.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { getOp } from "../../../src/ops/registry.js";
import { evaluate, newGraph } from "../../helpers/helpers.js";

const { Tensor } = gw.data;

const quantize = (dtype, values) => Array.from(castValues(values, dtype));

test("the narrow dtypes are built in", () => {
    const expected = { "fp4_e2m1": 4, "fp8_e4m3": 8, "fp8_e5m2": 8, "bfloat16": 16, "int4": 4, "uint4": 4 };
    for (const [name, bits] of Object.entries(expected)) {
        assert.ok(gw.dtypes.list().includes(name), name);
        assert.equal(getDType(name).bits, bits, name);
        assert.ok(getDType(name).packed, name);
    }
    assert.equal(getDType("float32").packed, null);
});

test("FP4 (E2M1) holds exactly +-{0, 0.5, 1, 1.5, 2, 3, 4, 6}", () => {
    const all = Array.from({ "length": 1201 }, (_, index) => (index - 600) / 100);
    const values = [...new Set(quantize("float4_e2m1", all).map(Math.abs))].sort((a, b) => a - b);
    assert.deepEqual(values, [0, 0.5, 1, 1.5, 2, 3, 4, 6]);
});

test("quantization rounds to the nearest value, ties to even, and saturates", () => {
    // Nearest value.
    assert.deepEqual(quantize("float4_e2m1", [0.3, 1.2, 1.3, -0.3]), [0.5, 1, 1.5, -0.5]);
    // Halfway cases go to the value with an even bit pattern, as in IEEE.
    assert.deepEqual(quantize("float4_e2m1", [2.5, 3.5, 5]), [2, 4, 4]);
    // Out of range: the largest value, not infinity.
    assert.deepEqual(quantize("float4_e2m1", [100, -100, Infinity, -Infinity]), [6, -6, 6, -6]);
    // No NaN in this format: it becomes zero.
    assert.deepEqual(quantize("float4_e2m1", [NaN]), [0]);
    // Values the format can hold come back unchanged.
    assert.deepEqual(quantize("float4_e2m1", [0, 0.5, 1.5, -6]), [0, 0.5, 1.5, -6]);
    assert.ok(Object.is(quantize("float4_e2m1", [-0])[0], -0));
});

test("FP8 E4M3 and E5M2 trade precision for range", () => {
    // E4M3: finer steps, largest value 448, a NaN but no infinity.
    assert.deepEqual(quantize("fp8_e4m3", [0.3, 1.2, 448, 1000, -1000]), [0.3125, 1.25, 448, 448, -448]);
    assert.ok(Number.isNaN(quantize("fp8_e4m3", [NaN])[0]));
    assert.deepEqual(quantize("fp8_e4m3", [Infinity]), [448]);
    // Its smallest positive value is 2^-9.
    assert.deepEqual(quantize("fp8_e4m3", [2 ** -9, 2 ** -11]), [2 ** -9, 0]);

    // E5M2: coarser steps, largest value 57344, with infinity.
    assert.deepEqual(quantize("fp8_e5m2", [0.3, 1.2, 1000, 57344, 1e9]), [0.3125, 1.25, 1024, 57344, 57344]);
    assert.deepEqual(quantize("fp8_e5m2", [Infinity, -Infinity]), [Infinity, -Infinity]);
    assert.ok(Number.isNaN(quantize("fp8_e5m2", [NaN])[0]));
});

test("bfloat16 is the upper half of a float32", () => {
    const values = [0.3, 1.2, -123.456, 3.0e38, 1.0e-30];
    const expected = values.map((value) => {
        // Round the float32 bits to 16 bits, to nearest even.
        const bits = new Uint32Array(new Float32Array([value]).buffer)[0];
        const rounded = (bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16;
        return new Float32Array(new Uint32Array([rounded << 16]).buffer)[0];
    });
    assert.deepEqual(quantize("bfloat16", values), expected);
});

test("4-bit integers round and saturate", () => {
    assert.deepEqual(quantize("int4", [0.4, 0.6, 2.5, 3.5, 7, 8, 100, -8, -9, NaN]), [0, 1, 2, 4, 7, 7, 7, -8, -8, 0]);
    assert.deepEqual(quantize("uint4", [0.6, 15, 16, -1]), [1, 15, 15, 0]);
});

test("a narrow tensor is stored packed", async () => {
    const before = gw.memory();
    using tensor = new Tensor([0.3, 1.2, 5, -100, 0], [5], { "dtype": "float4_e2m1" });
    assert.equal(tensor.dtype, "float4_e2m1");
    // Five 4-bit elements take three bytes, not twenty.
    assert.equal(gw.memory().bytes.host, before.bytes.host + 3);
    assert.equal((await tensor.bytes()).length, 3);

    // data() gives the values as numbers; they are already rounded.
    const values = await tensor.data();
    assert.ok(values instanceof Float32Array);
    assert.deepEqual(Array.from(values), [0.5, 1, 4, -6, 0]);
    assert.deepEqual(Array.from(await tensor.data("int32")), [0, 1, 4, -6, 0]);
});

test("bytes() and fromBytes() round-trip every dtype", async () => {
    const samples = [0, 1, -1, 0.5, 3, 7, -6, 100];
    for (const dtype of gw.dtypes.list().filter((name) => name !== "bool")) {
        using tensor = new Tensor(samples, [2, 4], { dtype });
        using copy = Tensor.fromBytes(await tensor.bytes(), [2, 4], dtype);
        assert.equal(copy.dtype, dtype);
        assert.deepEqual(Array.from(await copy.data()), Array.from(await tensor.data()), dtype);
    }
    assert.throws(() => Tensor.fromBytes(new Uint8Array(3), [8], "float4_e2m1"), /need 4 bytes, but got 3/);
    assert.throws(() => Tensor.fromBytes(new Uint8Array(3), [1], "float32"), /need 4 bytes, but got 3/);
    assert.throws(() => Tensor.fromBytes([1, 2], [2], "uint8"), /must be a Uint8Array/);
});

test("the packed layout puts the first element in the lowest bits", async () => {
    // FP4 codes: 1.0 is 0b0010, -6.0 is 0b1111.
    using fp4 = new Tensor([1, -6, 0.5], [3], { "dtype": "float4_e2m1" });
    assert.deepEqual(Array.from(await fp4.bytes()), [0xf2, 0x01]);
    // FP8 E4M3: 1.0 is sign 0, exponent 7, mantissa 0.
    using fp8 = new Tensor([1, -1], [2], { "dtype": "fp8_e4m3" });
    assert.deepEqual(Array.from(await fp8.bytes()), [0x38, 0xb8]);
    // bfloat16 is little-endian: 1.0 is 0x3f80.
    using bf16 = new Tensor([1], [1], { "dtype": "bfloat16" });
    assert.deepEqual(Array.from(await bf16.bytes()), [0x80, 0x3f]);
});

test("ops.cast quantizes inside a graph", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [4]);
    const fp8 = ops.cast(x, "fp8_e4m3");
    const fp4 = ops.cast(x, "float4_e2m1");
    const back = ops.cast(fp4, "float32");

    const [asFp8, asFp4, restored] = await evaluate(graph, [fp8, fp4, back], {
        "feeds": { "x": [[0.3, 1.2, 5, 1000], [4]] }
    });
    assert.equal(asFp8.dtype, "fp8_e4m3");
    assert.deepEqual(asFp8.values, [0.3125, 1.25, 5, 448]);
    assert.equal(asFp4.dtype, "float4_e2m1");
    assert.deepEqual(asFp4.values, [0.5, 1, 4, 6]);
    assert.equal(restored.dtype, "float32");
    assert.deepEqual(restored.values, [0.5, 1, 4, 6]);
});

test("arithmetic on a narrow dtype stays narrow, and results are rounded", async () => {
    const { graph, ops } = newGraph();
    const a = ops.input("a", [3], "float4_e2m1");
    const b = ops.input("b", [3], "float4_e2m1");
    const sum = ops.add(a, b);
    const product = ops.mul(a, b);
    assert.equal(sum.dtype, "float4_e2m1");

    const [added, multiplied] = await evaluate(graph, [sum, product], {
        "feeds": { "a": [[1, 1.5, 4], [3], "float4_e2m1"], "b": [[1.5, 1.5, 6], [3], "float4_e2m1"] }
    });
    // 1 + 1.5 = 2.5 -> 2 (tie, to even); 1.5 + 1.5 = 3; 4 + 6 = 10 -> 6 (saturated).
    assert.deepEqual(added.values, [2, 3, 6]);
    // 1.5; 2.25 -> 2; 24 -> 6.
    assert.deepEqual(multiplied.values, [1.5, 2, 6]);
});

test("mixing a narrow dtype with another widens first", () => {
    assert.equal(promote("float4_e2m1", "float4_e2m1"), "float4_e2m1");
    assert.equal(promote("float4_e2m1", "fp8_e4m3"), "float32");
    assert.equal(promote("fp8_e4m3", "fp8_e5m2"), "float32");
    assert.equal(promote("fp8_e4m3", "float32"), "float32");
    assert.equal(promote("fp8_e4m3", "float64"), "float64");
    assert.equal(promote("bfloat16", "int32"), "float32");
    assert.equal(promote("int4", "int4"), "int4");
    assert.equal(promote("int4", "int32"), "int32");
    assert.equal(promote("int4", "uint4"), "int16");
    assert.equal(promote("uint4", "bool"), "uint8");

    const { ops } = newGraph();
    const narrow = ops.input("narrow", [2], "float4_e2m1");
    // A plain number is not rounded to FP4: 0.01 would become 0.
    assert.equal(ops.mul(narrow, 0.01).dtype, "float32");
    assert.equal(ops.sqrt(narrow).dtype, "float4_e2m1");
    assert.equal(ops.reduceMean(narrow).dtype, "float4_e2m1");
});

test("a plain number next to bfloat16 is bfloat16 where float32 holds it, but float32 in an op's own arithmetic", () => {
    // bfloat16 has float32's exponents: no number float32 keeps becomes 0 in it, as 0.01 does in
    // FP4. So a number takes it, as next to float16, and `y * 0.25` stays on the GPU's matrix units
    // (step 9 of the hardening plan); one float32 does not hold is float64 (bfloat16's own rounding
    // would saturate it to its largest value).
    const { graph, ops } = newGraph();
    const y = ops.cast(ops.input("y", [2, 3]), "bfloat16");
    assert.equal(ops.mul(y, 0.25).dtype, "bfloat16");
    assert.equal(ops.add(y, 1).dtype, "bfloat16");
    assert.equal(ops.div(y, 3).dtype, "bfloat16");
    assert.equal(ops.mul(y, Infinity).dtype, "bfloat16");
    assert.equal(ops.mul(y, 1e39).dtype, "float64");
    assert.equal(ops.mul(ops.cast(y, "fp8_e4m3"), 0.25).dtype, "float32", "the other packed floats as before");
    // An op's decomposition and gradient rule calculate bfloat16 in float32 through their numbers,
    // as before: sigmoid's 1s, and the 1 of its gradient's y (1 - y).
    const result = ops.sigmoid(y);
    const decomposed = buildDecomposition(getOp("sigmoid"), [{ "shape": [2, 3], "dtype": "bfloat16" }], {}, { "shape": [2, 3], "dtype": "bfloat16" });
    assert.ok(decomposed.graph.nodes.some((node) => node.op === "div" && node.outputs[0].dtype === "float32"), "1 / (1 + exp(-x)) in float32");
    gradients(graph, ops, ops.reduceSum(ops.cast(result, "float32")), [y]);
    const oneLess = graph.nodes.find((node) => node.op === "sub" && node.inputs[1] === result);
    assert.equal(oneLess?.outputs[0].dtype, "float32", "1 - y in float32");
    // Outside them, the flag is off again.
    assert.equal(ops.mul(y, 0.5).dtype, "bfloat16");
});

test("a dense layer with FP8 weights computes in float32", async () => {
    // Narrow storage, wider compute: weights are kept in FP8 and cast up before the matmul.
    const { graph, ops } = newGraph();
    const x = ops.input("x", [1, 2]);
    const weights = graph.addVariable("weights", [2, 2], { "dtype": "fp8_e4m3", "initialValue": [0.3, 1.2, -0.7, 2] });
    const output = ops.matmul(x, ops.cast(ops.read(weights), "float32"));
    assert.equal(output.dtype, "float32");

    const variables = new VariableStore(graph);
    // The variable holds the rounded weights.
    assert.deepEqual(Array.from(variables.get("weights").data), [0.3125, 1.25, -0.6875, 2]);
    const [result] = await evaluate(graph, [output], { "feeds": { "x": [[1, 1], [1, 2]] }, variables });
    assert.deepEqual(result.values, [0.3125 - 0.6875, 1.25 + 2]);
});

test("integer sums do not wrap before they saturate", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [1, 4], "int4");
    const y = ops.input("y", [4, 1], "int4");
    // 4 * 7 * 7 = 196: beyond int8, far beyond int4. The result must be the int4 maximum.
    const [product] = await evaluate(graph, [ops.matmul(x, y)], {
        "feeds": { "x": [[7, 7, 7, 7], [1, 4], "int4"], "y": [[7, 7, 7, 7], [4, 1], "int4"] }
    });
    assert.equal(product.dtype, "int4");
    assert.deepEqual(product.values, [7]);
});

// --- The dtype classes ------------------------------------------------------------------------

const { Integer, Float, Codebook, DType } = gw.dtypes;

test("Integer describes an integer of any width", async () => {
    const int5 = new Integer({ "bits": 5 });
    assert.ok(int5 instanceof DType);
    assert.equal(int5.name, "int5");
    assert.equal(int5.kind, "int");
    assert.equal(int5.bits, 5);
    assert.equal(int5.signed, true);
    assert.equal(String(int5), "int5");
    assert.equal(new Integer({ "bits": 13, "signed": false }).name, "uint13");
    // The native widths are the native types.
    assert.equal(new Integer({ "bits": 8 }).name, "int8");
    assert.equal(new Integer({ "bits": 32, "signed": false }).name, "uint32");

    // The object is used wherever a dtype is accepted.
    using tensor = new Tensor([-100, 2.5, 100], [3], { "dtype": int5 });
    assert.equal(tensor.dtype, "int5");
    assert.deepEqual(Array.from(await tensor.data()), [-16, 2, 15]);
    assert.deepEqual(Array.from(await tensor.data(new Integer({ "bits": 2 }))), [-2, 1, 1]);

    assert.throws(() => new Integer({ "bits": 0 }), /bits must be an integer from 1 to 32/);
    assert.throws(() => new Integer({ "bits": 33 }), /bits must be an integer from 1 to 32/);
    assert.throws(() => new Integer({ "bits": 2.5 }), /bits must be an integer from 1 to 32/);
    assert.throws(() => new Integer(), /bits must be an integer/);
    assert.throws(() => {
        int5.bits = 6;
    }, TypeError);
});

test("Float describes a float by its exponent and mantissa", async () => {
    const tiny = new Float({ "exponentBits": 3, "mantissaBits": 2 });
    assert.equal(tiny.name, "float6_e3m2");
    assert.equal(tiny.kind, "float");
    assert.equal(tiny.bits, 6);
    assert.equal(tiny.exponentBits, 3);
    assert.equal(tiny.mantissaBits, 2);
    assert.equal(tiny.infinity, false);
    assert.equal(tiny.nan, false);
    assert.deepEqual(quantize(tiny, [1.1, 1000, Infinity, NaN]), [1, 28, 28, 0]);

    // With infinity (and therefore NaN), as in IEEE 754.
    const ieee = new Float({ "exponentBits": 5, "mantissaBits": 2, "infinity": true });
    assert.equal(ieee.name, "float8_e5m2_ieee");
    assert.equal(ieee.nan, true);
    assert.deepEqual(quantize(ieee, [1e9, Infinity]), [57344, Infinity]);
    assert.deepEqual(quantize(ieee, sampleNumbers()), quantize("fp8_e5m2", sampleNumbers()));

    // A NaN without infinity: the layout of FP8 E4M3.
    const nanOnly = new Float({ "exponentBits": 4, "mantissaBits": 3, "nan": true });
    assert.equal(nanOnly.name, "float8_e4m3_nan");
    assert.deepEqual(quantize(nanOnly, sampleNumbers()), quantize("fp8_e4m3", sampleNumbers()));

    // The same exponent and mantissa without either: every pattern is a number, so more range.
    assert.deepEqual(quantize(new Float({ "exponentBits": 4, "mantissaBits": 3 }), [1000, NaN]), [480, 0]);
    assert.deepEqual(quantize(new Float({ "exponentBits": 5, "mantissaBits": 2 }), [1e9, Infinity]), [114688, 114688]);

    // The industry names are the same layouts.
    assert.deepEqual(quantize(new Float({ "exponentBits": 2, "mantissaBits": 1 }), sampleNumbers()), quantize("fp4_e2m1", sampleNumbers()));
    assert.deepEqual(quantize(new Float({ "exponentBits": 8, "mantissaBits": 7, "infinity": true }), sampleNumbers()), quantize("bfloat16", sampleNumbers()));

    // The layouts of the native floats give the native types.
    assert.equal(new Float({ "exponentBits": 5, "mantissaBits": 10, "infinity": true }).name, "float16");
    assert.equal(new Float({ "exponentBits": 8, "mantissaBits": 23, "infinity": true }).name, "float32");

    using tensor = new Tensor([0.3, 1.2, 5], [3], { "dtype": tiny });
    assert.equal(tensor.dtype, "float6_e3m2");
    assert.equal((await tensor.bytes()).length, 3);
});

test("Float rejects layouts that cannot work", () => {
    assert.throws(() => new Float({ "exponentBits": 0, "mantissaBits": 3 }), /exponentBits must be an integer from 1 to 11/);
    assert.throws(() => new Float({ "exponentBits": 3 }), /mantissaBits must be an integer/);
    assert.throws(() => new Float({ "exponentBits": 20, "mantissaBits": 20 }), /exponentBits must be an integer from 1 to 11/);
    assert.throws(() => new Float({ "exponentBits": 8, "mantissaBits": 30 }), /at most 32 bits/);
    assert.throws(() => new Float({ "exponentBits": 4, "mantissaBits": 3, "infinity": true, "nan": false }), /must also have NaN/);
    assert.throws(() => new Float({ "exponentBits": 11, "mantissaBits": 4 }), /exponentBits must be 1 to 10/);
    assert.throws(() => new Float({ "exponentBits": 1, "mantissaBits": 4, "infinity": true }), /exponentBits must be 2 to 11/);
    assert.throws(() => new Float({ "exponentBits": 6, "mantissaBits": 0, "infinity": true }), /needs at least 1 mantissa bit/);
    assert.throws(() => new Float({ "exponentBits": 8, "mantissaBits": 15, "nan": true }), /more than 16 bits must have both/);
});

test("Codebook describes any set of values", async () => {
    // Ternary weights.
    const ternary = new Codebook({ "levels": [-1, 0, 1] });
    assert.equal(ternary.bits, 2);
    assert.equal(ternary.kind, "float");
    assert.match(ternary.name, /^codebook2_[0-9a-f]{8}$/);
    assert.deepEqual(ternary.levels, [-1, 0, 1]);
    assert.deepEqual(quantize(ternary, [-3, -0.4, 0.2, 0.6, NaN]), [-1, 0, 0, 1, 0]);

    using tensor = new Tensor([0.9, -0.9, 0.1, 0.7, -0.2], [5], { "dtype": ternary });
    assert.equal(tensor.dtype, ternary.name);
    assert.equal((await tensor.bytes()).length, 2);
    assert.deepEqual(Array.from(await tensor.data()), [1, -1, 0, 1, 0]);

    // The same levels are the same dtype; other levels are another.
    assert.equal(new Codebook({ "levels": [-1, 0, 1] }).name, ternary.name);
    assert.notEqual(new Codebook({ "levels": [-1, 0, 2] }).name, ternary.name);

    // Uneven levels, as learned quantization produces, under a chosen name.
    const learned = new Codebook({ "levels": [-0.8, -0.1, 0.05, 0.4], "name": "test_learned" });
    assert.equal(learned.name, "test_learned");
    assert.deepEqual(quantize("test_learned", [-1, -0.3, 0, 0.3]).map((value) => Math.round(value * 100) / 100), [-0.8, -0.1, 0.05, 0.4]);

    assert.throws(() => new Codebook({ "levels": [0, 1], "name": "test_learned" }), /already defined/);
    assert.throws(() => new Codebook({ "levels": [0, 1], "name": "float32" }), /already defined/);
    assert.throws(() => new Codebook({ "levels": [] }), /non-empty array of finite numbers/);
    assert.throws(() => new Codebook({ "levels": [0, Infinity] }), /finite numbers/);
    assert.throws(() => new Codebook({ "levels": [0, 1, 2], "bits": 1 }), /3 levels need between 2 and 16 bits/);
    assert.throws(() => new Codebook(), /non-empty array/);
});

test("dtype objects work inside graphs, which store their names", async () => {
    const { graph, ops } = newGraph();
    const fp6 = new Float({ "exponentBits": 3, "mantissaBits": 2 });
    const x = ops.input("x", [3]);
    const narrow = ops.cast(x, fp6);
    assert.equal(narrow.dtype, "float6_e3m2");
    assert.equal(narrow.node.attrs.dtype, "float6_e3m2");

    const stored = ops.input("stored", [3], new Integer({ "bits": 3 }));
    assert.equal(stored.dtype, "int3");
    const weights = graph.addVariable("weights", [3], { "dtype": new Codebook({ "levels": [-1, 0, 1] }), "initialValue": [0.7, -0.2, -5] });
    assert.match(weights.dtype, /^codebook2_/);
    assert.equal(ops.constant([1, 2, 3], [3], new Integer({ "bits": 4 })).dtype, "int4");

    const variables = new VariableStore(graph);
    assert.deepEqual(Array.from(variables.get("weights").data), [1, 0, -1]);
    const [result] = await evaluate(graph, [narrow], { "feeds": { "x": [[1.1, 1000, -0.3], [3]] }, variables });
    assert.deepEqual(result.values, [1, 28, -0.3125]);
});

// --- Dtypes created from their name -----------------------------------------------------------

// A spread of numbers: around zero, around powers of two, halfway cases, large and tiny.
function sampleNumbers() {
    const numbers = [0, -0, NaN, Infinity, -Infinity, 1e-30, -1e-30, 1e30, -1e30];
    for (let power = -20; power <= 20; power++) {
        for (const factor of [1, 1.0625, 1.125, 1.25, 1.375, 1.5, 1.75, 1.999]) {
            numbers.push(factor * 2 ** power, -factor * 2 ** power);
        }
    }
    // A fixed pseudo-random sequence, so the test is repeatable.
    let state = 12345;
    for (let i = 0; i < 2000; i++) {
        state = (state * 1103515245 + 12345) % 2 ** 31;
        numbers.push((state / 2 ** 31 - 0.5) * 2 ** ((i % 40) - 20));
    }
    return numbers;
}

test("a dtype name is enough: integers of any width", async () => {
    assert.equal(hasDType("int5"), true);
    assert.equal(getDType("int5").bits, 5);
    assert.equal(getDType("uint13").signed, false);
    // Created on first use, then listed.
    assert.ok(gw.dtypes.list().includes("uint13"));

    assert.deepEqual(quantize("int5", [-100, -16, -3.5, 2.5, 15, 16, 100]), [-16, -16, -4, 2, 15, 15, 15]);
    assert.deepEqual(quantize("uint1", [-1, 0.4, 0.6, 7]), [0, 0, 1, 1]);
    assert.deepEqual(quantize("int1", [-5, -0.6, 0, 3]), [-1, -1, 0, 0]);
    assert.deepEqual(quantize("uint13", [8191, 8192, 9000]), [8191, 8191, 8191]);
    assert.deepEqual(quantize("int24", [8388607, 8388608, -8388608, -9000000]), [8388607, 8388607, -8388608, -8388608]);
    assert.deepEqual(quantize("uint31", [2 ** 31 - 1, 2 ** 31, 3e9]), [2 ** 31 - 1, 2 ** 31 - 1, 2 ** 31 - 1]);
    assert.deepEqual(quantize("int31", [-(2 ** 30), -(2 ** 31)]), [-(2 ** 30), -(2 ** 30)]);

    // The native widths keep their typed arrays.
    assert.equal(getDType("int8").packed, null);
    assert.equal(getDType("uint32").packed, null);
});

test("a dtype name is enough: floats of any layout", () => {
    assert.equal(getDType("float6_e3m2").bits, 6);
    // The same layout as the industry FP4.
    const numbers = sampleNumbers();
    assert.deepEqual(quantize("float4_e2m1", numbers), quantize("fp4_e2m1", numbers));
    // A single NaN and no infinity: the layout of the industry FP8 E4M3.
    assert.deepEqual(quantize("float8_e4m3_nan", numbers), quantize("fp8_e4m3", numbers));
    // The plain names always mean "every pattern is a number".
    assert.deepEqual(quantize("float8_e4m3", [1000, NaN]), [480, 0]);
    assert.deepEqual(quantize("float8_e5m2", [1e9, Infinity]), [114688, 114688]);
    // "_ieee" reserves the highest exponent: the same layout as bfloat16 and as FP8 E5M2.
    assert.deepEqual(quantize("float16_e8m7_ieee", numbers), quantize("bfloat16", numbers));
    assert.deepEqual(quantize("float8_e5m2_ieee", numbers), quantize("fp8_e5m2", numbers));
    // Without "_ieee" the highest exponent holds numbers, so the range doubles and nothing is infinite.
    assert.deepEqual(quantize("float8_e5m2_ieee", [1e9, Infinity]), [57344, Infinity]);
    assert.deepEqual(quantize("fp8_e5m2", [1e9, Infinity]), [57344, Infinity]);
    assert.deepEqual(quantize("fp8_e4m3", [1e9]), [448]);
    assert.deepEqual(quantize("float6_e3m2", [1e9, Infinity, NaN]), [28, 28, 0]);
});

test("names that do not add up are rejected", () => {
    assert.throws(() => getDType("float8_e4m2"), /make 7 bits, not 8/);
    assert.throws(() => getDType("float40_e8m31"), /at most 32 bits/);
    assert.throws(() => getDType("float20_e12m7"), /exponentBits must be/);
    assert.throws(() => getDType("int33"), /between 1 and 32 bits/);
    assert.throws(() => getDType("int0"), /Unknown dtype/);
    assert.throws(() => getDType("float7_e6m0_ieee"), /needs at least 1 mantissa bit/);
    assert.throws(() => getDType("float7"), /Unknown dtype.*int<bits>/);
    assert.equal(hasDType("float8_e4m2"), false);
    assert.equal(hasDType("int33"), false);
    assert.equal(hasDType(42), false);
});

test("float16 and float32 layouts match the native types bit for bit", () => {
    // Away from overflow (where a narrow dtype saturates and the native type gives infinity).
    const numbers = sampleNumbers().filter((value) => !(Math.abs(value) > 60000));
    // The codec itself: the names of these two layouts are the native dtypes (core-edge-cases).
    const codec = (exponentBits, mantissaBits) => {
        const { codeOf, valueOf } = floatCodec({ exponentBits, mantissaBits, "ieee": true });
        return numbers.map((value) => valueOf(codeOf(value)));
    };
    assert.deepEqual(codec(5, 10), Array.from(new Float16Array(numbers), Number));
    assert.deepEqual(codec(8, 23), Array.from(new Float32Array(numbers), Number));
    // float64 is beyond 32 bits, but its precision can be approached: 31 bits here.
    assert.equal(getDType("float31_e8m22_ieee").array, Float32Array);
    assert.equal(getDType("float32_e10m21").array, Float64Array);
});

test("the calculated float codec agrees with a table of all values", () => {
    const numbers = sampleNumbers();
    for (const [exponentBits, mantissaBits] of [[1, 0], [1, 3], [2, 1], [2, 5], [3, 2], [4, 3], [5, 2], [5, 6], [6, 0], [8, 3]]) {
        for (const ieee of [false, true]) {
            // Infinity and NaN need two exponents and a mantissa bit to tell them apart.
            if (ieee && (exponentBits < 2 || mantissaBits < 1)) {
                continue;
            }
            const calculated = floatCodec({ exponentBits, mantissaBits, ieee });
            const table = minifloatTable({ exponentBits, mantissaBits, "infinity": ieee, "nan": ieee });
            const lookedUp = tableCodec(table);
            const label = `e${exponentBits}m${mantissaBits}${ieee ? " ieee" : ""}`;
            // Every code decodes to the table's value...
            table.forEach((value, code) => assert.deepEqual(calculated.valueOf(code), value, `${label} valueOf(${code})`));
            // ...and every number rounds to the same value.
            for (const number of numbers) {
                // With no mantissa bits there is no "even" neighbour. IEEE 754 then rounds a
                // tie away from zero, which the calculated codec does; the table cannot know.
                const magnitude = Math.abs(number);
                if (mantissaBits === 0 && magnitude / 2 ** Math.floor(Math.log2(magnitude)) === 1.5) {
                    continue;
                }
                assert.deepEqual(calculated.valueOf(calculated.codeOf(number)), lookedUp.valueOf(lookedUp.codeOf(number)), `${label} quantize(${number})`);
            }
        }
    }
});

test("wide floats round like float32 with fewer mantissa bits", () => {
    // float24_e8m15_ieee keeps the top 24 bits of a float32; float20_e8m11_ieee the top 20.
    const numbers = sampleNumbers().filter(Number.isFinite);
    for (const [dtype, dropped] of [["float24_e8m15_ieee", 8], ["float20_e8m11_ieee", 12]]) {
        const expected = numbers.map((value) => {
            const bits = new Uint32Array(new Float32Array([value]).buffer)[0];
            const half = 2 ** (dropped - 1);
            // Round to nearest even on the dropped bits, with arithmetic that cannot overflow 32 bits.
            const kept = Math.floor(bits / 2 ** dropped);
            const rest = bits % 2 ** dropped;
            const rounded = rest > half || (rest === half && kept % 2 === 1) ? kept + 1 : kept;
            return new Float32Array(new Uint32Array([rounded * 2 ** dropped]).buffer)[0];
        });
        // Compared on float32 inputs, so that the bit trick above sees the same number.
        assert.deepEqual(quantize(dtype, numbers.map(Math.fround)), expected, dtype);
    }
});

test("any width packs tightly and survives a round trip", async () => {
    const samples = [0, 1, -1, 0.5, 3, 7, -6, 100, 12345.678, -99999, 1e-3];
    const widths = {
        "uint1": 1, "int3": 3, "int5": 5, "uint7": 7, "int12": 12, "uint13": 13, "int17": 17, "int24": 24, "uint31": 31,
        "float6_e3m2": 6, "float12_e5m6": 12, "float20_e8m11_ieee": 20, "float24_e8m15_ieee": 24, "float32_e8m23_ieee": 32
    };
    for (const [dtype, bits] of Object.entries(widths)) {
        using tensor = new Tensor(samples, [samples.length], { dtype });
        const bytes = await tensor.bytes();
        assert.equal(bytes.length, Math.ceil((samples.length * bits) / 8), dtype);
        using copy = Tensor.fromBytes(bytes, [samples.length], dtype);
        assert.deepEqual(Array.from(await copy.data()), quantize(dtype, samples), dtype);
    }
});

test("generated dtypes work in graphs like any other", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [3]);
    const narrow = ops.cast(x, "int3");
    const squared = ops.mul(narrow, narrow);
    assert.equal(squared.dtype, "int3");
    assert.equal(ops.add(narrow, ops.cast(x, "uint5")).dtype, "int16");
    assert.equal(ops.add(ops.cast(x, "int20"), ops.cast(x, "uint8")).dtype, "int32");
    assert.equal(ops.add(ops.cast(x, "float32_e10m21"), x).dtype, "float64");

    const [result] = await evaluate(graph, [squared], { "feeds": { "x": [[1.4, -2, 3], [3]] } });
    // 1, 4 -> 3 (int3 holds -4 to 3), 9 -> 3.
    assert.deepEqual(result.values, [1, 3, 3]);
});
