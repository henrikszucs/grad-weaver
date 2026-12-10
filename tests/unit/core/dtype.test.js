import assert from "node:assert/strict";
import { test } from "node:test";
import { castValues, defineDType, getDType, inferDType, promote, valuesFrom } from "../../../src/core/dtype/index.js";

test("built-in dtypes are registered, each with its typed array", () => {
    const expected = {
        "float16": Float16Array,
        "float32": Float32Array,
        "float64": Float64Array,
        "int8": Int8Array,
        "int16": Int16Array,
        "int32": Int32Array,
        "uint8": Uint8Array,
        "uint16": Uint16Array,
        "uint32": Uint32Array,
        "bool": Uint8Array
    };
    for (const [name, array] of Object.entries(expected)) {
        assert.equal(getDType(name).array, array, name);
    }
    assert.equal(getDType("int8").signed, true);
    assert.equal(getDType("uint8").signed, false);
});

test("an unknown dtype is an error that lists the known ones", () => {
    assert.throws(() => getDType("float7"), /Unknown dtype "float7".*float32/);
});

test("a dtype cannot be defined twice, and must be well formed", () => {
    assert.throws(() => defineDType({ "name": "float32", "kind": "float", "bits": 32, "array": Float32Array }), /already defined/);
    assert.throws(() => defineDType({ "name": "odd", "kind": "complex", "bits": 32, "array": Float32Array }), /kind/);
    assert.throws(() => defineDType({ "name": "odd", "kind": "float", "bits": 0, "array": Float32Array }), /bits/);
    assert.throws(() => defineDType({ "name": "odd", "kind": "float", "bits": 32, "array": Array }), /typed array/);
});

test("every supported typed array implies a dtype", () => {
    assert.equal(inferDType(new Float16Array(1)).name, "float16");
    assert.equal(inferDType(new Float32Array(1)).name, "float32");
    assert.equal(inferDType(new Float64Array(1)).name, "float64");
    assert.equal(inferDType(new Int8Array(1)).name, "int8");
    assert.equal(inferDType(new Int16Array(1)).name, "int16");
    assert.equal(inferDType(new Int32Array(1)).name, "int32");
    // A Uint8Array means uint8, never bool.
    assert.equal(inferDType(new Uint8Array(1)).name, "uint8");
    assert.equal(inferDType(new Uint16Array(1)).name, "uint16");
    assert.equal(inferDType(new Uint32Array(1)).name, "uint32");
    assert.equal(inferDType(new BigInt64Array(1)), undefined);
    assert.equal(inferDType(new Uint8ClampedArray(1)), undefined);
});

test("promotion picks the dtype that holds both", () => {
    assert.equal(promote("bool", "bool"), "bool");
    assert.equal(promote("bool", "int32"), "int32");
    assert.equal(promote("int32", "float32"), "float32");
    assert.equal(promote("float32", "bool"), "float32");
    // Same kind: the wider one.
    assert.equal(promote("int8", "int32"), "int32");
    assert.equal(promote("uint16", "uint8"), "uint16");
    assert.equal(promote("float16", "float64"), "float64");
    // A float keeps its own width when it meets an integer.
    assert.equal(promote("int32", "float16"), "float16");
    assert.equal(promote("bool", "uint8"), "uint8");
});

test("mixing signed and unsigned integers picks a type that holds both", () => {
    assert.equal(promote("uint8", "int8"), "int16");
    assert.equal(promote("int8", "uint16"), "int32");
    assert.equal(promote("uint8", "int32"), "int32");
    // No 64-bit integer exists, so this falls back to the widest float.
    assert.equal(promote("uint32", "int32"), "float64");
    assert.equal(promote("int8", "uint32"), "float64");
});

test("casting converts values and always copies", () => {
    const floats = new Float32Array([-1.7, 0, 0.4, 2.9, NaN]);
    assert.deepEqual(Array.from(castValues(floats, "int32")), [-1, 0, 0, 2, 0]);
    assert.deepEqual(Array.from(castValues(floats, "bool")), [1, 0, 1, 1, 1]);
    assert.notEqual(castValues(floats, "float32"), floats);
    // Out-of-range values wrap, as typed arrays do.
    assert.deepEqual(Array.from(castValues(new Float32Array([300, -1]), "uint8")), [44, 255]);
    assert.deepEqual(Array.from(castValues(new Int32Array([200]), "int8")), [-56]);
    // float64 keeps what float32 cannot.
    assert.equal(castValues(new Float64Array([0.1]), "float64")[0], 0.1);
    assert.notEqual(castValues(new Float64Array([0.1]), "float32")[0], 0.1);
});

test("valuesFrom copies plain arrays into the host representation", () => {
    assert.ok(valuesFrom([1, 2], "float32") instanceof Float32Array);
    assert.deepEqual(Array.from(valuesFrom([0, 5, -2], "bool")), [0, 1, 1]);
});
