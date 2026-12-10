import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";

const { Tensor } = gw.data;

test("a tensor keeps its shape, dtype and values", async () => {
    const tensor = new Tensor(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]);
    assert.deepEqual(tensor.shape, [2, 3]);
    assert.equal(tensor.dtype, "float32");
    assert.deepEqual(Array.from(await tensor.data()), [1, 2, 3, 4, 5, 6]);
    tensor.dispose();
});

test("the dtype comes from the typed array, the option, or defaults to float32", () => {
    using fromInts = new Tensor(new Int32Array([1, 2]), [2]);
    using fromArray = new Tensor([1, 2], [2]);
    using asBool = new Tensor([0, 3], [2], { "dtype": "bool" });
    using converted = new Tensor(new Float32Array([1.9, -1.9]), [2], { "dtype": "int32" });
    assert.equal(fromInts.dtype, "int32");
    assert.equal(fromArray.dtype, "float32");
    assert.equal(asBool.dtype, "bool");
    assert.equal(converted.dtype, "int32");
});

test("every typed array gives a tensor of the matching dtype", async () => {
    const arrays = {
        "float16": Float16Array,
        "float32": Float32Array,
        "float64": Float64Array,
        "int8": Int8Array,
        "int16": Int16Array,
        "int32": Int32Array,
        "uint8": Uint8Array,
        "uint16": Uint16Array,
        "uint32": Uint32Array
    };
    for (const [dtype, TypedArray] of Object.entries(arrays)) {
        using tensor = new Tensor(TypedArray.of(1, 2, 3), [3]);
        assert.equal(tensor.dtype, dtype);
        const values = await tensor.data();
        assert.ok(values instanceof TypedArray, dtype);
        assert.deepEqual(Array.from(values), [1, 2, 3]);
    }
    // A Uint8Array can also be read as booleans, on request.
    using flags = new Tensor(Uint8Array.of(0, 1), [2], { "dtype": "bool" });
    assert.equal(flags.dtype, "bool");
});

test("data() returns a copy, optionally converted", async () => {
    using tensor = new Tensor(new Float32Array([1.5, 0]), [2]);
    const copy = await tensor.data();
    copy[0] = 99;
    assert.deepEqual(Array.from(await tensor.data()), [1.5, 0]);
    assert.deepEqual(Array.from(await tensor.data("int32")), [1, 0]);
    assert.deepEqual(Array.from(await tensor.data("bool")), [1, 0]);
});

test("a scalar has an empty shape", async () => {
    using scalar = new Tensor([7], []);
    assert.deepEqual(scalar.shape, []);
    assert.deepEqual(Array.from(await scalar.data()), [7]);
});

test("invalid input is rejected with a clear error", () => {
    assert.throws(() => new Tensor("abc", [3]), /typed array or an array/);
    assert.throws(() => new Tensor([1, 2, 3], [2, 2]), /needs 4 values, but got 3/);
    assert.throws(() => new Tensor([1], [-1]), /Invalid dimension/);
    assert.throws(() => new Tensor([1], [1.5]), /Invalid dimension/);
    assert.throws(() => new Tensor([1], [gw.ops.BATCH]), /Invalid dimension/);
    assert.throws(() => new Tensor(new Uint8ClampedArray(2), [2]), /pass the "dtype" option/);
    assert.throws(() => new Tensor(new BigInt64Array(2), [2]), /64-bit integer arrays are not supported/);
    assert.throws(() => new Tensor([1], [1], { "dtype": "float7" }), /Unknown dtype/);
});

test("the shape cannot be changed from outside", () => {
    const shape = [2];
    using tensor = new Tensor([1, 2], shape);
    shape[0] = 5;
    assert.deepEqual(tensor.shape, [2]);
    assert.throws(() => tensor.shape.push(1), TypeError);
});

test("dispose() frees the tensor, and can be called twice", async () => {
    const tensor = new Tensor([1, 2], [2]);
    assert.equal(tensor.disposed, false);
    tensor.dispose();
    tensor.dispose();
    assert.equal(tensor.disposed, true);
    await assert.rejects(tensor.data(), /disposed/);
});

test("gw.memory() counts live tensors and their bytes", () => {
    const before = gw.memory();
    const a = new Tensor(new Float32Array(10), [10]);
    const b = new Tensor(new Int32Array(4), [2, 2]);

    const during = gw.memory();
    assert.equal(during.tensors, before.tensors + 2);
    assert.equal(during.bytes.host, before.bytes.host + 40 + 16);

    a.dispose();
    b.dispose();
    assert.deepEqual(gw.memory(), before);
});

test("a \"using\" declaration disposes the tensor at the end of the block", () => {
    const before = gw.memory();
    let escaped;
    {
        using tensor = new Tensor([1, 2, 3], [3]);
        escaped = tensor;
        assert.equal(gw.memory().tensors, before.tensors + 1);
    }
    assert.equal(escaped.disposed, true);
    assert.deepEqual(gw.memory(), before);
});

test("the snapshot from gw.memory() cannot change the counters", () => {
    const snapshot = gw.memory();
    snapshot.tensors = 1000;
    snapshot.bytes.host = 1000;
    assert.notEqual(gw.memory().tensors, 1000);
    assert.notEqual(gw.memory().bytes.host, 1000);
});

test("a tensor is on the host; to() gives a copy on the host, which a CPU resource's memory is", async () => {
    const cpu = await gw.backend.addResource({ "backend": "js" });
    try {
        using tensor = new Tensor([1.5, -2, 3], [3], { "dtype": "fp8_e4m3" });
        assert.equal(tensor.resource, "host");
        for (const where of ["host", cpu]) {
            using copy = await tensor.to(where);
            assert.equal(copy.resource, "host");
            assert.equal(copy.dtype, "fp8_e4m3");
            assert.deepEqual(copy.shape, [3]);
            assert.notEqual(copy, tensor);
            assert.deepEqual(await copy.bytes(), await tensor.bytes());
        }
        using bools = new Tensor([0, 1, 1], [3], { "dtype": "bool" });
        using copied = await bools.to("host");
        assert.deepEqual(Array.from(await copied.data()), [0, 1, 1]);
    } finally {
        await gw.backend.removeResource(cpu);
    }
});

test("to() refuses an unknown resource, something that is not one, and a disposed tensor", async () => {
    const tensor = new Tensor([1, 2], [2]);
    await assert.rejects(tensor.to("nowhere"), /Unknown resource "nowhere"/);
    await assert.rejects(tensor.to(3), TypeError);
    tensor.dispose();
    await assert.rejects(tensor.to("host"), /disposed/);
});
