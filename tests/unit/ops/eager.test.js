// gw.ops.eager on the CPU (src/ops/eager/): an op of the builder on tensors gives the interpreter's
// results, bit for bit, numbers fed as the constants the builder would make of them; ops of several
// outputs, of an array of inputs, with optional inputs, and of one's own; the steps all ops share,
// up to a number of them and of bytes; what it refuses. The conformance sweep runs eagerly in
// tests/conformance/eager.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { defaultResource } from "../../../src/backend/registry.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { onResource, Tensor } from "../../../src/core/tensor/index.js";
import { BYTE_LIMIT, STEP_LIMIT, steps } from "../../../src/ops/eager/eager.js";
import { assertSameValues, newGraph } from "../../helpers/helpers.js";

const { eager } = gw.ops;

// The interpreter's results of the builder's `name` on `args`, tensors given as inputs and
// numbers as the constants the builder makes of them.
async function interpreted(name, args) {
    const { graph, ops } = newGraph();
    const feeds = {};
    const symbolic = (value) => {
        if (!(value instanceof Tensor)) {
            return value;
        }
        const input = `x${Object.keys(feeds).length}`;
        feeds[input] = value;
        return ops.input(input, value.shape, value.dtype);
    };
    const given = ops[name](...args.map((argument) => (Array.isArray(argument) ? argument.map(symbolic) : symbolic(argument))));
    const results = run(graph, { feeds, "fetches": Array.isArray(given) ? given : [given] });
    const values = await Promise.all(results.map(async (tensor) => ({ "shape": tensor.shape, "dtype": tensor.dtype, "values": await tensor.data() })));
    results.forEach((tensor) => tensor.dispose());
    return values;
}

// Asserts that the eager op gives what the interpreter gives, bit for bit.
async function agrees(name, ...args) {
    const given = await eager[name](...args);
    const actual = Array.isArray(given) ? given : [given];
    const expected = await interpreted(name, args);
    assert.equal(actual.length, expected.length, `${name}: its results`);
    for (const [k, tensor] of actual.entries()) {
        assert.deepEqual(tensor.shape, expected[k].shape, `${name}: the shape of result ${k}`);
        assert.equal(tensor.dtype, expected[k].dtype, `${name}: the dtype of result ${k}`);
        assert.equal(tensor.resource, "host");
        assertSameValues(await tensor.data(), expected[k].values, `${name}, result ${k}`);
        tensor.dispose();
    }
}

const values = [1.5, -0, NaN, -3, Infinity, 0.25, -7, 2];

test("an eager op gives the interpreter's results, bit for bit, with numbers fed as the constants the builder makes of them", async () => {
    using x = new Tensor(values, [2, 4]);
    using y = new Tensor(values.map((value) => value * 0.5 - 1), [2, 4]);
    using i = new Tensor([1, -2, 3, 2 ** 31 - 1], [4], { "dtype": "int32" });
    using u = new Tensor([1, 2, 200, 255], [4], { "dtype": "uint8" });
    using h = new Tensor([0.1, -2.5, 65504, 3], [4], { "dtype": "bfloat16" });
    for (const scale of [0.5, -0, NaN, -Infinity, 3]) {
        await agrees("mul", x, scale);
        await agrees("sub", scale, x);
    }
    await agrees("add", x, y);
    using w = new Tensor(values.map((value) => 2 - value), [4, 2]);
    await agrees("matmul", x, w);
    await agrees("exp", x);
    await agrees("softmax", x, -1);
    await agrees("reduceSum", x, [1], true);
    await agrees("transpose", x, [1, 0]);
    await agrees("cast", x, "int32");
    await agrees("clip", x, -1, 1);
    // A number held by the integer: of its dtype; one it does not hold: a float, as in a graph.
    await agrees("mul", i, 3);
    await agrees("add", i, 0.5);
    await agrees("add", u, 300);
    await agrees("mul", h, 0.1);
    assert.equal((await eager.add(u, 300)).dtype, "float32");
});

test("eager ops of several results, of an array of inputs, with optional inputs, and of one's own", async () => {
    using x = new Tensor([1, 2, 3, 4, 5, 6], [2, 3]);
    await agrees("split", x, [1, 2], 1);
    await agrees("concat", [x, x], 0);
    await agrees("stack", [x, x], 2);
    await agrees("einsum", "ij->ji", x);
    await agrees("einsum", "ij,kj->ik", x, x);
    using q = new Tensor(Array.from({ "length": 24 }, (_, k) => Math.sin(k)), [1, 3, 2, 4]);
    using mask = new Tensor([1, 0, 1, 1, 1, 1, 0, 1, 1], [3, 3], { "dtype": "bool" });
    await agrees("attention", q, q, q);
    await agrees("attention", q, q, q, mask);
    await agrees("attention", q, q, q, null, true);
    // An op defined after the eager ops were first used is one too.
    assert.equal("eagerTestTwice" in eager, false);
    gw.ops.define({ "name": "eagerTestTwice", "inputs": ["x"], "shape": ([shape]) => shape, "dtype": ([dtype]) => dtype, "decompose": (ops, [v]) => ops.add(v, v) });
    assert.equal("eagerTestTwice" in eager, true);
    assert.ok(Object.keys(eager).includes("eagerTestTwice"));
    await agrees("eagerTestTwice", x);
});

test("the eager ops refuse by name the five that make a graph's own values, and tensors on two places", async () => {
    using x = new Tensor([1, 2], [2]);
    await assert.rejects(eager.input("x", [2]), /not an eager op: the inputs of an eager op are the tensors it is given/);
    await assert.rejects(eager.constant(1), /new gw\.data\.Tensor/);
    await assert.rejects(eager.read("w"), /variables are a model's/);
    await assert.rejects(eager.assign("w", x), /variables are a model's/);
    await assert.rejects(eager.dim(x, 0), /tensor\.shape\[axis\]/);
    for (const name of ["input", "constant", "read", "assign", "dim"]) {
        assert.equal(name in eager, false, name);
        assert.ok(!Object.keys(eager).includes(name), name);
    }
    assert.equal(eager.notAnOp, undefined);
    assert.throws(() => {
        eager.add = null;
    }, TypeError);
    using there = onResource({ "resource": "gpu-a", "device": { "free": () => {} }, "buffer": {} }, [2], "float32");
    await assert.rejects(eager.add(x, there), (error) => error instanceof TypeError && /gw\.ops\.eager\.add\(\) has tensors on two places, the host and resource "gpu-a"/.test(error.message));
    // What the builder refuses, as in a layer.
    await assert.rejects(eager.matmul(x, x), /matmul/);
});

test("the eager ops share their steps: one per signature, whatever the numbers, up to their limits, freed by clear()", async () => {
    eager.clear();
    const resource = await defaultResource();
    const before = gw.memory().bytes[resource] ?? 0;
    using x = new Tensor(new Float32Array(1000).fill(1), [1000]);
    for (const scale of [1, 2, 3, -0, NaN]) {
        (await eager.mul(x, scale)).dispose();
    }
    (await eager.add(x, x)).dispose();
    assert.equal(steps.size, 2);
    assert.ok(steps.bytes > 0 && (gw.memory().bytes[resource] ?? 0) - before === steps.bytes, "what they hold is counted");
    // A step per shape, the oldest let go past the limit.
    for (let length = 1; length <= STEP_LIMIT + 10; length++) {
        using y = new Tensor(new Float32Array(length), [length]);
        (await eager.neg(y)).dispose();
    }
    assert.equal(steps.size, STEP_LIMIT);
    // Past the bytes, too: steps on a million values each hold 4 MB or more.
    eager.clear();
    for (let k = 0; k < 24; k++) {
        using big = new Tensor(new Float32Array(1_000_000 + k), [1_000_000 + k]);
        (await eager.exp(big)).dispose();
    }
    assert.ok(steps.size < 24 && steps.bytes <= BYTE_LIMIT, `${steps.size} steps hold ${steps.bytes} bytes`);
    eager.clear();
    assert.equal(steps.size, 0);
    assert.equal(gw.memory().bytes[resource] ?? 0, before);
});

test("the eager ops let go of the steps of a resource that is removed", async () => {
    using x = new Tensor([1, 2], [2]);
    (await eager.neg(x)).dispose();
    assert.ok(steps.size > 0);
    await gw.backend.removeResource(await defaultResource());
    assert.equal(steps.size, 0);
    // The next call runs on a default resource again.
    using y = await eager.neg(x);
    assert.deepEqual(Array.from(await y.data()), [-1, -2]);
});
