import assert from "node:assert/strict";
import { test } from "node:test";
import { castValues, defineDType, getDType, inferDType, promote, valuesFrom } from "../src/core/dtype.js";

test("built-in dtypes are registered", () => {
    assert.equal(getDType("float32").array, Float32Array);
    assert.equal(getDType("int32").array, Int32Array);
    assert.equal(getDType("bool").array, Uint8Array);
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

test("dtypes are inferred only from unambiguous typed arrays", () => {
    assert.equal(inferDType(new Float32Array(1)).name, "float32");
    assert.equal(inferDType(new Int32Array(1)).name, "int32");
    assert.equal(inferDType(new Uint8Array(1)), undefined);
});

test("promotion picks the dtype that holds both", () => {
    assert.equal(promote("bool", "bool"), "bool");
    assert.equal(promote("bool", "int32"), "int32");
    assert.equal(promote("int32", "float32"), "float32");
    assert.equal(promote("float32", "bool"), "float32");
});

test("casting converts values and always copies", () => {
    const floats = new Float32Array([-1.7, 0, 0.4, 2.9, NaN]);
    assert.deepEqual(Array.from(castValues(floats, "int32")), [-1, 0, 0, 2, 0]);
    assert.deepEqual(Array.from(castValues(floats, "bool")), [1, 0, 1, 1, 1]);
    assert.notEqual(castValues(floats, "float32"), floats);
});

test("valuesFrom copies plain arrays into the host representation", () => {
    assert.ok(valuesFrom([1, 2], "float32") instanceof Float32Array);
    assert.deepEqual(Array.from(valuesFrom([0, 5, -2], "bool")), [0, 1, 1]);
});
