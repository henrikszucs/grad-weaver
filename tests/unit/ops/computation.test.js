// gw.ops.Computation on the CPU (src/ops/eager/): its results are the interpreter's, bit for bit;
// a step per signature, kept up to `signatures` of them; numbers that change compile nothing;
// tensors on two places refused; where it runs; what it frees, and when; what it refuses.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { defaultResource } from "../../../src/backend/registry.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { onResource, Tensor } from "../../../src/core/tensor/index.js";
import { STEPS } from "../../../src/ops/eager/computation.js";
import { assertSameValues, CPU, newGraph } from "../../helpers/helpers.js";

const { Computation } = gw.ops;

// A tensor of a GPU resource that is not there: what the refusals look at is where it is.
const elsewhere = (resource) => onResource({ resource, "device": { "free": () => {} }, "buffer": {} }, [4], "float32");

const VALUES = [1.5, -0, NaN, -3, Infinity, 0.25];

test("a Computation gives the interpreter's results, bit for bit, with numbers fed as the builder's constants", async () => {
    const call = (ops, x, scale) => [ops.mul(ops.add(x, scale), ops.sqrt(ops.abs(x))), ops.reduceSum(ops.mul(x, scale), [0]), ops.reduceMax(x)];
    using x = new Tensor(VALUES, [6]);
    using computation = new Computation({ call });
    for (const scale of [0.5, -0, NaN, 3]) {
        const { graph, ops } = newGraph();
        const fetches = call(ops, ops.input("x", [6]), ops.constant(scale, [], "float32"));
        const expected = run(graph, { "feeds": { x }, fetches });
        const actual = await computation.run([x, scale]);
        for (let k = 0; k < fetches.length; k++) {
            assert.deepEqual(actual[k].shape, expected[k].shape);
            assert.equal(actual[k].dtype, expected[k].dtype);
            assert.equal(actual[k].resource, "host");
            assertSameValues(await actual[k].data(), await expected[k].data(), `scale ${scale}, result ${k}`);
        }
        [...actual, ...expected].forEach((tensor) => tensor.dispose());
    }
    // Four numbers, one step.
    assert.equal(computation[STEPS].size, 1);
});

test("a Computation keeps a step per signature, the newest `signatures` of them, and a number's value is none of it", async () => {
    using computation = new Computation({ "call": (ops, x, s) => ops.mul(x, s), "signatures": 2 });
    using a = new Tensor([1, 2, 3], [3]);
    using b = new Tensor([1, 2, 3, 4], [2, 2]);
    using c = new Tensor([1, 2, 3], [3], { "dtype": "float64" });
    const values = async (x, s) => {
        using y = await computation.run([x, s]);
        return Array.from(await y.data());
    };
    assert.deepEqual(await values(a, 2), [2, 4, 6]);
    assert.deepEqual(await values(a, 3), [3, 6, 9]);
    assert.equal(computation[STEPS].size, 1);
    // Another shape, another step.
    assert.deepEqual(await values(b, 2), [2, 4, 6, 8]);
    assert.equal(computation[STEPS].size, 2);
    // Another dtype too; the oldest step, a's, is dropped.
    assert.deepEqual(await values(c, -1), [-1, -2, -3]);
    assert.equal(computation[STEPS].size, 2);
    // A tensor of shape [] gives a number of another dtype: a signature of its own.
    using half = new Tensor([0.5], [], { "dtype": "float64" });
    assert.deepEqual(await values(c, half), [0.5, 1, 1.5]);
    assert.equal(computation[STEPS].size, 2);
});

test("a Computation refuses tensors on two places, saying where each is and to move them with to()", async () => {
    using computation = new Computation({ "call": (ops, x, y) => ops.add(x, y) });
    using host = new Tensor([1, 2, 3, 4], [4]);
    using there = elsewhere("gpu-a");
    using other = elsewhere("gpu-b");
    await assert.rejects(computation.run([host, there]), (error) => error instanceof TypeError && /the host and resource "gpu-a".*to\(\)/.test(error.message));
    await assert.rejects(computation.run([there, other]), (error) => error instanceof TypeError && /resource "gpu-a" and resource "gpu-b"/.test(error.message));
    // A Computation on a resource takes tensors on the host, which it moves there, but not another's.
    const resource = await gw.backend.addResource({ "backend": CPU.name });
    try {
        using named = new Computation({ "call": (ops, x, y) => ops.add(x, y), resource });
        await assert.rejects(named.run([host, there]), (error) => error instanceof TypeError && error.message.includes(`runs on resource "${resource}", but a tensor given to it is on resource "gpu-a"`));
        using sum = await named.run([host, host]);
        assert.deepEqual(Array.from(await sum.data()), [2, 4, 6, 8]);
    } finally {
        await gw.backend.removeResource(resource);
    }
});

test("a Computation of tensors on the host runs on the default CPU resource, and frees its steps when disposed", async () => {
    const resource = await defaultResource();
    assert.equal(gw.backend.listResources().find(({ id }) => id === resource).backend, CPU.name);
    using x = new Tensor(new Float32Array(1000).fill(2), [1000]);
    const before = gw.memory().bytes[resource] ?? 0;
    const computation = new Computation({ "call": (ops, v) => ops.exp(ops.neg(v)) });
    const y = await computation.run([x]);
    y.dispose();
    assert.ok((gw.memory().bytes[resource] ?? 0) > before, "its kept step holds memory of the resource");
    computation.dispose();
    computation.dispose();
    assert.equal(gw.memory().bytes[resource] ?? 0, before, "disposed, it holds none");
    await assert.rejects(computation.run([x]), /disposed/);
});

test("a Computation lets go of the steps of a resource that is removed", async () => {
    const resource = await gw.backend.addResource({ "backend": CPU.name });
    using computation = new Computation({ "call": (ops, v) => ops.add(v, 1), resource });
    using x = new Tensor([1, 2], [2]);
    using y = await computation.run([x]);
    assert.deepEqual(Array.from(await y.data()), [2, 3]);
    assert.equal(computation[STEPS].size, 1);
    await gw.backend.removeResource(resource);
    assert.equal(computation[STEPS].size, 0);
    await assert.rejects(computation.run([x]), /Unknown resource/);
});

test("a step that its Computation drops while a run of it goes on is disposed once that run ends", async () => {
    const resource = await defaultResource();
    const before = gw.memory().bytes[resource] ?? 0;
    const computation = new Computation({ "call": (ops, v) => ops.mul(v, 2), "signatures": 1 });
    const tensors = [100, 200, 300, 400].map((length) => new Tensor(Array.from({ length }, (_, k) => k + 1), [length]));
    try {
        // Four signatures at once, of which it keeps one: each run's step is dropped by the next.
        const results = await Promise.all(tensors.map((x) => computation.run([x])));
        for (const [k, result] of results.entries()) {
            assert.deepEqual(Array.from(await result.data()), Array.from({ "length": 100 * (k + 1) }, (_, j) => 2 * (j + 1)));
            result.dispose();
        }
        assert.equal(computation[STEPS].size, 1);
    } finally {
        tensors.forEach((tensor) => tensor.dispose());
        computation.dispose();
    }
    // Had a dropped step not been disposed, its memory would still be counted.
    assert.equal(gw.memory().bytes[resource] ?? 0, before);
});

test("a Computation refuses what is not a computation of its inputs: other arguments, values, inputs, variables and options", async () => {
    using x = new Tensor([1, 2, 3, 4], [2, 2]);
    using computation = new Computation({ "call": (ops, v) => ops.matmul(v, v) });
    await assert.rejects(computation.run(x), /takes a Computation's inputs as an array/);
    await assert.rejects(computation.run([x, "2"]), /input 1 is a string/);
    await assert.rejects(computation.run([[1, 2]]), /input 0 is an array/);
    const given = async (call) => {
        using made = new Computation({ call });
        return made.run([x]);
    };
    await assert.rejects(given(() => 3), /must give a value made with the op builder/);
    await assert.rejects(given(() => []), /non-empty array/);
    await assert.rejects(given((ops, v) => ops.add(v, ops.input("other", [2, 2]))), /made an input of its own/);
    // What the builder refuses, as in a layer.
    await assert.rejects(given((ops, v) => ops.matmul(v, ops.constant([1, 2, 3], [3, 1]))), /do not match/);
    assert.throws(() => new Computation({ "call": (ops, v) => v, "resorce": "x" }), /there is no option "resorce"/);
    assert.throws(() => new Computation({}), /needs "call"/);
    assert.throws(() => new Computation({ "call": (ops, v) => v, "signatures": 0 }), RangeError);
    assert.throws(() => new Computation({ "call": (ops, v) => v, "fallback": "host" }), /"error" or "resource:<id>"/);
    assert.throws(() => new Computation({ "call": (ops, v) => v, "resource": "nowhere" }), /Unknown resource "nowhere"/);
});
