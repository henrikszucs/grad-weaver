// Edge cases of ops, gradients, the graph and its serialization.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { gradients } from "../../../src/core/compiler/autodiff.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { getDType } from "../../../src/core/dtype/index.js";
import { BATCH, batchTimes } from "../../../src/core/graph/batch.js";
import { deserializeGraph, hashGraph, serializeGraph } from "../../../src/core/graph/serialize.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor } from "../../../src/core/tensor/index.js";
import { defineOp, listOps } from "../../../src/ops/registry.js";
import { assertClose, evaluate, newGraph } from "../../helpers/helpers.js";

// --- Gradients --------------------------------------------------------------------------------

test("gradients exist when the batch dimension is not the first one", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 3], "float64");
    const feeds = { "x": [[1, 2, 3, 4, 5, 6], [2, 3], "float64"] };

    // A reduction of a transposed value: its gradient is reshaped from [batch] to [1, batch].
    const reduced = ops.reduceSum(ops.mul(ops.reduceSum(ops.transpose(x), [0]), 10));
    // Broadcasting against a tensor with more dimensions: [5, batch, 3] is summed to [1, batch, 3].
    const broadcast = ops.reduceSum(ops.add(x, ops.constant(new Float64Array(15), [5, 1, 3])));
    const [fromReduced, fromBroadcast] = gradients(graph, ops, reduced, [x]).concat(gradients(graph, ops, broadcast, [x]));
    assert.deepEqual(fromReduced.shape, [BATCH, 3]);
    const [first, second] = await evaluate(graph, [fromReduced, fromBroadcast], { feeds });
    assert.deepEqual(first.values, [10, 10, 10, 10, 10, 10]);
    assert.deepEqual(second.values, [5, 5, 5, 5, 5, 5]);
});

test("reshape may regroup dimensions on either side of the batch, but not across it", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 2, 3]);
    assert.deepEqual(ops.reshape(x, [1, BATCH, 6]).shape, [1, BATCH, 6]);
    assert.deepEqual(ops.reshape(ops.reshape(x, [1, BATCH, 3, 2]), [BATCH, 6]).shape, [BATCH, 6]);
    assert.throws(() => ops.reshape(x, [2, BATCH, 3]), /batch dimension must stay between the same elements/);
    assert.throws(() => ops.reshape(x, [6]), /the batch dimension must stay, as one dimension/);
});

test("reshape merges the batch dimension with the dimensions behind it, and splits it again", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [BATCH, 2, 3]);
    const rows = ops.reshape(x, [-1, 3]);
    assert.deepEqual(rows.shape, [batchTimes(2), 3]);
    assert.equal(rows.shape[0], batchTimes(2), "a multiple is one symbol, so === compares it");
    assert.deepEqual(ops.reshape(x, [-1]).shape, [batchTimes(6)]);
    assert.deepEqual(ops.reshape(rows, [-1, 2, 3]).shape, [BATCH, 2, 3]);
    assert.deepEqual(ops.reshape(rows, [BATCH, -1]).shape, [BATCH, 6]);
    assert.deepEqual(ops.reshape(ops.reshape(x, [1, BATCH, 6]), [1, -1, 3]).shape, [1, batchTimes(2), 3]);
    // Explicit multiples are checked as -1 is worked out: the samples must stay whole.
    assert.deepEqual(ops.reshape(x, [batchTimes(2), 3]).shape, [batchTimes(2), 3]);
    assert.throws(() => ops.reshape(x, [batchTimes(4), 3]), /the number of elements differs/);
    assert.throws(() => ops.reshape(x, [2, -1]), /batch dimension must stay between the same elements/);
    assert.throws(() => ops.reshape(x, [-1, 4]), /no whole number of elements fits the -1/);
    assert.throws(() => ops.reshape(x, [-1, -1]), /only one dimension can be -1/);
    assert.throws(() => ops.reshape(ops.constant(new Float32Array(6), [2, 3]), [-1, 4]), /no whole number/);
    assert.deepEqual(ops.reshape(ops.constant(new Float32Array(6), [2, 3]), [3, -1]).shape, [3, 2]);
    // A multiple cannot be broadcast against the batch dimension (feeding one: runtime-edge-cases).
    assert.throws(() => ops.add(rows, ops.input("y", [BATCH, 3])), /cannot be broadcast/);
    // With a dimension of 0 in front of the batch dimension, neither shape has elements.
    assert.deepEqual(ops.reshape(ops.input("empty", [0, BATCH]), [0, batchTimes(5)]).shape, [0, batchTimes(5)]);
});

test("the gradient of a matrix applied to the last axis, with dimensions of 0", async () => {
    const count = (shape) => shape.reduce((product, size) => product * size, 1);
    // [a, b, the a fed]: no columns of a; no rows next to the batch dimension; no columns of b.
    for (const [aShape, bShape, fed] of [[[BATCH, 3, 0], [0, 4], [2, 3, 0]], [[BATCH, 0, 3], [3, 4], [2, 0, 3]], [[2, BATCH, 3], [3, 0], [2, 2, 3]]]) {
        const { graph, ops } = newGraph();
        const a = ops.input("a", aShape, "float64");
        const b = ops.input("b", bShape, "float64");
        const [da, db] = gradients(graph, ops, ops.reduceSum(ops.mul(ops.matmul(a, b), 2)), [a, b]);
        const feeds = { "a": [new Array(count(fed)).fill(1), fed, "float64"], "b": [new Array(count(bShape)).fill(1), bShape, "float64"] };
        const [ofA, ofB] = await evaluate(graph, [da, db], { feeds });
        assert.deepEqual(ofA.shape, fed);
        assert.deepEqual(ofB.shape, bShape);
        assert.ok([...ofA.values, ...ofB.values].every((value) => value === 0), `a of ${fed} and b of ${bShape}: nothing adds to the gradients`);
    }
});

test("conv3d of a volume with an empty axis that its pads make a result of gives zeros, as conv2d does", async () => {
    // The decomposition puts depths into the batch with a reshape, whose -1 an axis of 0 left open.
    for (const fedShape of [[BATCH, 2, 0, 4, 1], [2, 2, 0, 4, 1]]) {
        const { graph, ops } = newGraph();
        const x = ops.input("x", fedShape, "float32");
        const kernel = ops.constant([1, 2, 3, 4], [1, 2, 2, 1, 1], "float32");
        const y = ops.conv3d(x, kernel, [1, 1, 1], "valid", [1, 1, 1], 1, [0, 0, 1, 1, 0, 0]);
        const [result] = await evaluate(graph, [y], { "feeds": { "x": [[], [2, 2, 0, 4, 1], "float32"] } });
        assert.deepEqual(result.shape, [2, 2, 1, 3, 1]);
        assert.deepEqual(result.values, new Array(12).fill(0));
    }
});

test("a multiple of the batch dimension resolves to the batch size times its factor", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2, 3], "float64");
    const merged = ops.reshape(x, [-1, 3]);
    const count = ops.dim(merged, 0);
    const sums = ops.reduceSum(merged, [0]);
    const mean = ops.reduceMean(merged, [0]);
    const back = ops.reshape(ops.mul(merged, 2), [-1, 2, 3]);
    const values = Array.from({ "length": 12 }, (_, index) => index);
    const [counted, summed, averaged, restored] = await evaluate(graph, [count, sums, mean, back], { "feeds": { "x": [values, [2, 2, 3], "float64"] } });
    assert.deepEqual(counted.values, [4]);
    assert.deepEqual(summed.values, [18, 22, 26]);
    assert.deepEqual(averaged.values, [4.5, 5.5, 6.5]);
    assert.deepEqual(restored.shape, [2, 2, 3]);
    assert.deepEqual(restored.values, values.map((value) => value * 2));
    // Its gradient is reshaped back, and a reduction over it divides by the real count.
    const [gradient] = gradients(graph, ops, ops.reduceSum(mean), [x]);
    assert.deepEqual(gradient.shape, [BATCH, 2, 3]);
    const [result] = await evaluate(graph, [gradient], { "feeds": { "x": [values, [2, 2, 3], "float64"] } });
    assert.deepEqual(result.values, values.map(() => 0.25));
});

test("a saved graph keeps multiples of the batch dimension, and format 3 still loads", () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2, 3]);
    ops.reshape(ops.reshape(x, [-1, 3]), [-1, 2, 3]);
    const data = serializeGraph(graph);
    assert.equal(data.format, 5);
    assert.deepEqual(data.nodes[1].attrs.shape, ["batch*2", 3]);
    const loaded = deserializeGraph(JSON.parse(JSON.stringify(data)));
    assert.equal(loaded.nodes[1].outputs[0].shape[0], batchTimes(2));
    assert.equal(hashGraph(loaded), hashGraph(graph));
    // Format 3 had no multiples: the same data reads as before.
    const plain = newGraph();
    plain.ops.reshape(plain.ops.input("x", [BATCH, 6]), [BATCH, 2, 3]);
    assert.ok(deserializeGraph({ ...serializeGraph(plain.graph), "format": 3 }));
    assert.throws(() => deserializeGraph({ ...data, "format": 6 }), /Unknown graph format 6; this version reads formats 3, 4 and 5/);
    for (const broken of ["batch*0", "batch*x", "batch*-2", "batch*1.5"]) {
        const bad = JSON.parse(JSON.stringify(data));
        bad.nodes[1].attrs.shape = [broken, 3];
        assert.throws(() => deserializeGraph(bad), /shape|attribute/i, broken);
    }
});

test("the gradient of a matmul whose inner dimension is the batch (a Gram matrix)", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2], "float64");
    const weights = ops.constant(new Float64Array([1, 2, 3, 4]), [2, 2]);
    const loss = ops.reduceSum(ops.mul(ops.matmul(ops.transpose(x), x), weights));
    const [gradient] = gradients(graph, ops, loss, [x]);
    const values = [1, 2, 3, 4, 5, 6];
    const [analytic] = await evaluate(graph, [gradient], { "feeds": { "x": [values, [3, 2], "float64"] } });

    const lossAt = async (point) => (await evaluate(graph, [loss], { "feeds": { "x": [point, [3, 2], "float64"] } }))[0].values[0];
    const numeric = [];
    for (let i = 0; i < values.length; i++) {
        const up = [...values];
        const down = [...values];
        up[i] += 1e-6;
        down[i] -= 1e-6;
        numeric.push((await lossAt(up) - await lossAt(down)) / 2e-6);
    }
    assertClose(analytic.values, numeric, 1e-6);
});

test("only what depends on a source is differentiated", () => {
    const { graph, ops } = newGraph();
    const features = ops.input("features", [BATCH, 3]);
    const weight = graph.addVariable("weight", []);
    // Work on input data alone: nothing here needs a gradient.
    const gram = ops.reduceSum(ops.matmul(ops.transpose(features), features));
    const loss = ops.mul(gram, ops.read(weight));
    const before = graph.nodes.length;
    const read = graph.nodes.find((node) => node.op === "read").outputs[0];
    const [gradient] = gradients(graph, ops, loss, [read]);
    assert.deepEqual(gradient.shape, []);
    // The seed and one product, not a backward pass through the data.
    assert.ok(graph.nodes.length - before <= 3, `${graph.nodes.length - before} nodes added`);
});

test("the first gradient is not rounded to the dtype of a narrow target", async () => {
    const { graph, ops } = newGraph();
    const coarse = new gw.dtypes.Codebook({ "levels": [-0.5, 0, 0.5] });
    const x = ops.input("x", [2]);
    const loss = ops.cast(ops.reduceSum(ops.mul(x, x)), coarse);
    const [gradient] = gradients(graph, ops, loss, [x]);
    assert.equal(gradient.dtype, "float32");
    const [result] = await evaluate(graph, [gradient], { "feeds": { "x": [[1, 2], [2]] } });
    assert.deepEqual(result.values, [2, 4]);
});

// --- Values -----------------------------------------------------------------------------------

test("32-bit integers multiply exactly, modulo 2^32", async () => {
    const { graph, ops } = newGraph();
    const a = ops.input("a", [2], "int32");
    const u = ops.input("u", [2], "uint32");
    const m = ops.input("m", [1, 2], "int32");
    const big = ops.input("big", [3], "int32");
    const feeds = {
        "a": [[2147483647, -2147483648], [2], "int32"],
        "u": [[4294967295, 65537], [2], "uint32"],
        "m": [[2147483647, 123456789], [1, 2], "int32"],
        "big": [[2147483647, 2147483647, 2], [3], "int32"]
    };
    const [signed, unsigned, product, sum] = await evaluate(graph, [ops.mul(a, a), ops.mul(u, u), ops.matmul(m, ops.transpose(m)), ops.reduceSum(big)], { feeds });
    assert.deepEqual(signed.values, [1, 0]);
    assert.deepEqual(unsigned.values, [1, Number((65537n * 65537n) % (2n ** 32n))]);
    assert.deepEqual(product.values, [Number(BigInt.asIntN(32, 2147483647n * 2147483647n + 123456789n * 123456789n))]);
    assert.deepEqual(sum.values, [0]);
});

test("a plain number keeps a tensor's integer dtype only if that dtype holds it", async () => {
    const { graph, ops } = newGraph();
    const bytes = ops.input("bytes", [2], "uint8");
    const ints = ops.input("ints", [2], "int32");
    const nibbles = ops.input("nibbles", [2], "int4");
    const halves = ops.input("halves", [2], "float16");
    const feeds = {
        "bytes": [[50, 200], [2], "uint8"],
        "ints": [[1, 2], [2], "int32"],
        "nibbles": [[7, 2], [2], "int4"],
        "halves": [[1, 2], [2], "float16"]
    };
    const within = ops.add(bytes, 255);
    const beyond = ops.add(bytes, 256);
    const huge = ops.add(2 ** 31, ints);
    const narrow = ops.add(nibbles, 1);
    const scaled = ops.mul(halves, 1e6);
    assert.equal(within.dtype, "uint8");
    assert.equal(beyond.dtype, "float32");
    assert.equal(huge.dtype, "float64");
    assert.equal(narrow.dtype, "int4");
    assert.equal(ops.add(nibbles, 8).dtype, "float32");
    assert.equal(ops.mul(halves, 0.5).dtype, "float16");
    assert.equal(scaled.dtype, "float32");

    const [compared, added, large, saturated, product] = await evaluate(graph, [ops.greater(bytes, 300), beyond, huge, narrow, scaled], { feeds });
    assert.deepEqual(compared.values, [0, 0]);
    assert.deepEqual(added.values, [306, 456]);
    assert.deepEqual(large.values, [2147483649, 2147483650]);
    assert.deepEqual(saturated.values, [7, 3]);
    assert.deepEqual(product.values, [1e6, 2e6]);
});

test("stopGradient keeps shape, dtype and values", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2], "int16");
    const stopped = ops.stopGradient(x);
    assert.deepEqual(stopped.shape, [BATCH, 2]);
    assert.equal(stopped.dtype, "int16");
    const [result] = await evaluate(graph, [stopped], { "feeds": { "x": [[1, -2, 3, -4], [2, 2], "int16"] } });
    assert.deepEqual(result.values, [1, -2, 3, -4]);
});

test("a composite op whose attribute holds the batch dimension runs in the interpreter at the step's batch size", async () => {
    // randomNormal's decomposition draws randomUniform of its shape, [batch, 2]: the interpreter
    // once ran decompositions without the batch size, and could not resolve it.
    const { graph, ops } = newGraph();
    const step = ops.input("step", [], "uint32");
    ops.input("x", [BATCH, 3]);
    const [normal, uniform] = await evaluate(graph, [ops.randomNormal(step, [BATCH, 2], 1, "s"), ops.randomUniform(step, [BATCH, 2], 1, "s/radius")], {
        "feeds": { "step": [[0], [], "uint32"], "x": [new Array(9).fill(0), [3, 3]] }
    });
    assert.deepEqual(normal.shape, [3, 2]);
    assert.deepEqual(uniform.shape, [3, 2]);
    assert.ok(normal.values.every(Number.isFinite));
});

test("a fetched value does not share memory with what was fed", async () => {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [2]);
    const fed = new Float32Array([1, 2]);
    using tensor = new Tensor(fed, [2]);
    const results = run(graph, { "feeds": { "x": tensor }, "fetches": [x, ops.reshape(x, [1, 2])] });
    fed[0] = 99;
    for (const result of results) {
        assert.deepEqual(Array.from(await result.data()), [1, 2]);
        result.dispose();
    }
});

// --- The graph --------------------------------------------------------------------------------

test("a constant must fit its shape and dtype, wherever it comes from", () => {
    const { graph } = newGraph();
    const constant = (value, shape, dtype) => graph.addNode("constant", [], { value, shape, dtype });
    assert.throws(() => constant(new Float32Array(2), [5], "float32"), /needs 5 values, but the constant has 2/);
    assert.throws(() => constant(new Float32Array(2), [BATCH], "float32"), /cannot have a batch dimension/);
    assert.throws(() => constant(new Float64Array(2), [2], "float32"), /needs its values in a Float32Array/);
    assert.throws(() => constant(Uint8Array.of(5, 0), [2], "bool"), /values that the dtype cannot represent/);
    assert.throws(() => constant(Float32Array.of(0.3, 100), [2], "fp4_e2m1"), /values that the dtype cannot represent/);
    assert.equal(constant(Float32Array.of(0.5, -6), [2], "fp4_e2m1").length, 1);
});

test("null is not a value for an attribute that must be set", () => {
    const { ops } = newGraph();
    const x = ops.input("x", [2, 3]);
    assert.throws(() => ops.reshape(x, null), /attribute "shape" must be of type shape/);
    assert.throws(() => ops.reduceSum(x, [0], null), /attribute "keepDims" must be of type bool/);
    assert.throws(() => ops.cast(x, null), /attribute "dtype" must be of type dtype/);
    assert.throws(() => ops.input(null, [2]), /non-empty name/);
    // "axes" may be left unset: null means all axes.
    assert.deepEqual(ops.reduceSum(x, null).shape, []);
});

test("a variable store knows variables that were declared after it was created", () => {
    const { graph, ops } = newGraph();
    graph.addVariable("first", [2], { "initialValue": [1, 2] });
    const variables = new VariableStore(graph);
    const late = graph.addVariable("late", [2], { "initialValue": [3, 4] });
    const [result] = run(graph, { "fetches": [ops.read(late)], variables });
    assert.deepEqual(Array.from(variables.get("late").data), [3, 4]);
    result.dispose();
    assert.throws(() => graph.addVariable("odd", [1], { "trainable": "yes" }), /"trainable" must be true or false/);
});

// --- Serialization ----------------------------------------------------------------------------

// A graph that uses every op, with attributes of every type.
function everyOp() {
    const { graph, ops } = newGraph();
    const x = ops.input("x", [BATCH, 2, 3]);
    const flat = ops.reshape(x, [BATCH, 6]);
    const weights = graph.addVariable("weights", [6, 2], { "trainable": false });
    const product = ops.matmul(flat, ops.read(weights));
    const mixed = ops.div(ops.sub(ops.add(product, 1), ops.mul(product, 2)), 3);
    const bent = ops.log(ops.exp(ops.sqrt(ops.abs(ops.neg(ops.relu(mixed))))));
    const clipped = ops.tanh(ops.minimum(ops.maximum(bent, -1), 2));
    const chosen = ops.select(ops.greater(bent, 0), clipped, ops.stopGradient(mixed));
    const moved = ops.broadcastTo(ops.transpose(chosen, [1, 0]), [4, 2, BATCH]);
    const size = ops.cast(ops.dim(x, 0), "float32");
    const reduced = ops.add(ops.reduceSum(moved, [0, 1], true), ops.reduceMax(moved, [0, 1], true));
    const total = ops.mul(reduced, ops.reduceMean(ops.cast(moved, "fp8_e4m3"), null));
    const special = ops.constant(new Float64Array([NaN, -0, Infinity]), [3], "float64");
    const counter = graph.addVariable("counter", [], { "dtype": "int32" });
    ops.assign(counter, ops.add(ops.read(counter), 1));
    // The convolutions, on the input as an image [batch, 2, 3, 1].
    const image = ops.reshape(x, [BATCH, 2, 3, 1]);
    const kernel = ops.constant([0.5, -1, 2, 0.25, 1, 1, -0.5, 3], [2, 2, 1, 2]);
    const convolved = ops.conv2d(image, kernel, [1, 1], "same");
    const back = ops.conv2dTranspose(convolved, kernel, [2, 3], [1, 1], "same");
    const kernelGradient = ops.conv2dKernelGradient(image, convolved, [2, 2], [1, 1], "same");
    // And of volumes, the input as [batch, 2, 3, 1, 1], with pads of their own.
    const volume = ops.reshape(x, [BATCH, 2, 3, 1, 1]);
    const deepKernel = ops.constant([0.5, -1, 2, 0.25, 1, 1, -0.5, 3], [2, 2, 1, 1, 2]);
    const deep = ops.conv3d(volume, deepKernel, [1, 1, 1], "valid", [1, 1, 1], 1, [1, 0, 1, 0, 0, 0]);
    const deepBack = ops.conv3dTranspose(deep, deepKernel, [2, 3, 1], [1, 1, 1], "valid", [1, 1, 1], 1, [1, 0, 1, 0, 0, 0]);
    const deepGradient = ops.conv3dKernelGradient(volume, deep, [2, 2, 1], [1, 1, 1], "valid", [1, 1, 1], 1, [1, 0, 1, 0, 0, 0]);
    // Pooling, of the image and the volume, and max pooling's gradient.
    const largest = ops.maxPool(image, [2, 2], [1, 2], "same");
    const pooled = [largest, ops.avgPool(volume, [2, 2, 1], null, "same"), ops.maxPoolGrad(image, largest, largest, [2, 2], [1, 2], "same")];
    // Resampling: the image scaled, blocks of its pixels as channels and back, and a transpose.
    const scaled = ops.resize(image, [4, 4], "lanczos3", false);
    const resampled = [ops.depthToSpace(ops.spaceToDepth(scaled, 2), 2), ops.resample(x, 2, 5, "nearest", true, true)];
    const convolutions = [back, kernelGradient, deepBack, deepGradient, ...pooled, ...resampled].map((value) => ops.reduceSum(value)).reduce((a, b) => ops.add(a, b));
    // Gathering and joining, and random numbers.
    const indices = ops.cast(ops.mul(flat, 3), "int32");
    const picked = ops.gather(ops.constant([1, 2, 3, 4, 5, 6], [3, 2]), indices);
    const joined = ops.slice(ops.concat([flat, ops.neg(flat)], 1), 1, 3, 6);
    const step = ops.input("step", [], "uint32");
    const draws = ops.randomUniform(step, [BATCH, 2], 3, "every op");
    const gathered = ops.add(ops.add(ops.reduceSum(ops.scatterAdd(indices, picked, 3)), ops.reduceSum(joined)), ops.reduceSum(draws));
    // Picking along an axis, and the ops that rearrange.
    const along = ops.constant([2, 0, -1, 2], [4], "int16");
    const slices = ops.indexAdd(ops.indexSelect(x, along, 2), along, -1, 3);
    // The largest of the 3 slices in 2 places, each named (-1 names none), and its gradient.
    const toward = ops.constant([1, -1, 0], [3], "int16");
    const byIndex = ops.indexMax(x, toward, 2, 2);
    const byIndexShares = ops.indexMaxGrad(x, toward, byIndex, byIndex, 2);
    // And with an index for every position, the input's own as integers: some name none of the 3.
    const own = ops.cast(ops.mul(x, 4), "int8");
    const elements = ops.addAlong(ops.takeAlong(x, own, 2), own, 2, 3);
    const arranged = [
        ops.flip(x, [1, 2]), ops.roll(x, -1, 2), ops.pad(x, [0, 0, 1, 0, 2, 2], "reflect"), ops.pad(x, [0, 0, 1, 1, 0, 0], "constant", 2),
        ops.tile(x, [1, 2, 1]), ops.repeat(x, 2, 1), ops.stack([x, x], 3), ops.oneHot(ops.cast(x, "int8"), 3),
        ops.classValue(x, ops.cast(ops.reduceMax(x, [2]), "int32")), ops.reduceWidened(ops.cast(x, "bfloat16"), "variance", [1], false, "float32"), byIndex, byIndexShares
    ].map((value) => ops.reduceSum(value)).reduce((a, b) => ops.add(a, b), ops.add(ops.reduceSum(slices), ops.reduceSum(elements)));
    // The other reductions, a scan, normal random numbers, sorts and top k's.
    const scanned = [
        ops.argMax(x, 2), ops.argMin(x, 1, true), ops.reduceMin(x, [1]), ops.logSumExp(x, [2], true), ops.reduceAny(x, [1]), ops.reduceAll(x),
        ops.cumulativeSum(x, 2, true, true), ops.randomNormal(step, [BATCH, 2], 4, "every op"),
        ops.argSort(x, 2, true), ops.sort(x, 1), ops.argTopK(x, 2, 2, false), ops.topK(x, 1, 1)
    ].map((value) => ops.reduceSum(value.dtype === "bool" ? ops.cast(value, "float32") : value)).reduce((a, b) => ops.add(ops.cast(a, "float32"), ops.cast(b, "float32")));
    // The composite ops.
    const one = ops.constant(1, [], "float32");
    const normal = ops.normalize(flat, ops.constant(2, [], "float32"), one, [1], 0.01);
    const backward = ops.normalizeGrad(flat, one, normal, ops.reduceMean(flat, [1], true), ops.variance(flat, [1], true), [1]);
    const given = ops.normalizeWith(flat, one, one, ops.reduceMean(flat, [1], true), ops.add(ops.variance(flat, [1], true), 0.01), [1]);
    const layer = ops.dense(flat, ops.constant(new Float32Array(12).fill(0.5), [6, 2]), ops.constant([1, -1], [2]), "relu");
    const convolved2 = ops.conv2dBias(image, kernel, ops.constant([0.5, -0.5], [2]), [1, 1], "same", "relu");
    const transposedProduct = ops.matmulTransposed(flat, ops.constant(new Float32Array(12).fill(0.25), [2, 6]), null, [1, 0]);
    const maxGradient = ops.reduceMaxGrad(flat, ops.reduceMax(flat, [1]), ops.reduceSum(flat, [1]), [1]);
    // Attention over 3 steps of 1 head of 2 numbers, and its gradient; with dropout too.
    const sequence = ops.reshape(flat, [BATCH, 3, 1, 2]);
    const attended = ops.attention(sequence, sequence, sequence, null, true);
    const attentionGradient = ops.attentionGrad(sequence, sequence, sequence, ops.constant(1, [], "bool"), attended, attended, true);
    const dropped = ops.attentionDropout(sequence, sequence, sequence, null, step, false, 0.25, 5, "every op");
    const droppedGradient = ops.attentionDropoutGrad(sequence, sequence, sequence, ops.constant(1, [], "bool"), step, dropped, dropped, false, 0.25, 5, "every op");
    // An LSTM of 3 steps and a GRU of 2, of one unit, and their gradients: every attribute set.
    const gates = ops.reshape(ops.concat([flat, flat], 1), [BATCH, 3, 4]);
    const lstmKernel = ops.constant([0.5, -0.25, 0.75, 0.1], [1, 4]);
    const remembered = ops.lstm(gates, lstmKernel, null, true, "softsign", "hardSigmoid", "bfloat16", "float32");
    const rememberedGradient = ops.lstmGrad(gates, lstmKernel, ops.constant(1, [], "bool"), remembered, remembered, true, "softsign", "hardSigmoid", "bfloat16", "float32");
    const parts = ops.reshape(flat, [BATCH, 2, 3]);
    const [gruKernel, gruBias] = [ops.constant([0.3, -0.6, 0.2], [1, 3]), ops.constant([0.1, 0.2, -0.1], [3])];
    const gated = ops.gru(parts, gruKernel, gruBias, ops.greater(ops.reshape(ops.slice(flat, 1, 0, 2), [BATCH, 2]), -0.4));
    const gatedGradient = ops.gruGrad(parts, gruKernel, gruBias, ops.constant(1, [], "bool"), gated, gated);
    const composites = [ops.softmax(flat), ops.logSoftmax(flat, 0), ops.sigmoid(flat), ops.variance(flat, [0], true), normal, backward, given, layer, convolved2, transposedProduct, maxGradient,
        attended, attentionGradient, dropped, droppedGradient, remembered, rememberedGradient, gated, gatedGradient, ops.einsum("bi,ij->bj", flat, ops.read(weights))]
        .map((value) => ops.reduceSum(value)).reduce((a, b) => ops.add(a, b));
    // Quantization.
    const quarter = ops.constant(0.25, []);
    const codes = ops.quantize(flat, quarter, "int8");
    const weight = ops.constant([1, -2, 3, 4, -5, 6, 7, -8, 0, 2, -1, 5], [6, 2], "int4");
    const columns = ops.constant([0.5, 2], [2]);
    const dequantizedProducts = ops.add(ops.reduceSum(ops.dequantizedMatmul(flat, weight, columns)), ops.reduceSum(ops.dequantizedDense(flat, weight, quarter, columns, "relu")));
    const quantized = ops.add(ops.add(ops.reduceSum(ops.dequantize(codes, quarter)), dequantizedProducts),
        ops.add(ops.reduceSum(ops.quantizedMatmul(codes, quarter, weight, columns)),
            ops.reduceSum(ops.fakeQuantize(flat, "int4"))));
    // The element-wise math, the bools and the activations.
    const positive = ops.add(ops.abs(flat), 1);
    const math = [ops.pow(positive, 2), ops.sin(flat), ops.cos(flat), ops.floor(flat), ops.ceil(flat), ops.round(flat), ops.trunc(flat), ops.sign(flat), ops.mod(flat, 3), ops.erf(flat),
        ops.log1p(positive), ops.expm1(flat), ops.square(flat), ops.reciprocal(positive), ops.rsqrt(positive), ops.clip(flat, -1, 1), ops.elu(flat, 0.5),
        ...["softplus", "softsign", "selu", "hardSigmoid", "hardSilu", "mish", "logSigmoid", "gelu", "geluExact", "silu"].map((name) => ops[name](flat))];
    const tests = [ops.equal(flat, 0), ops.less(flat, 1), ops.lessEqual(flat, 1), ops.greaterEqual(flat, 1), ops.notEqual(flat, 1), ops.isNaN(flat), ops.isFinite(flat)];
    const logic = ops.logicalXor(ops.logicalNot(ops.logicalAnd(tests[0], tests[1])), ops.logicalOr(tests[2], tests[3]));
    const elementwise = [...math, ...[...tests, logic].map((value) => ops.cast(value, "float32"))].map((value) => ops.reduceSum(value)).reduce((a, b) => ops.add(a, b));
    return { graph, "outputs": [ops.add(total, size), special, convolutions, gathered, composites, quantized, elementwise, arranged, scanned] };
}

test("every op and attribute type survives a round trip", async () => {
    const { graph, outputs } = everyOp();
    const used = new Set(graph.nodes.map((node) => node.op));
    assert.deepEqual(listOps().map((op) => op.name).filter((name) => !used.has(name) && !name.startsWith("test")), []);

    const restored = deserializeGraph(JSON.parse(JSON.stringify(serializeGraph(graph))));
    assert.equal(hashGraph(restored), hashGraph(graph));
    assert.equal(restored.getVariable("weights").trainable, false);

    const feeds = { "x": [Array.from({ "length": 12 }, (_, index) => index / 7 - 0.5), [2, 2, 3]], "step": [[3], [], "uint32"] };
    const restoredOutputs = outputs.map((output) => restored.nodes[output.node.id].outputs[0]);
    const expected = await evaluate(graph, outputs, { feeds });
    assert.deepEqual(await evaluate(restored, restoredOutputs, { feeds }), expected);
});

test("a saved graph carries its codebook dtypes", () => {
    const { graph, ops } = newGraph();
    const coarse = new gw.dtypes.Codebook({ "levels": [-1, 0, 1], "name": "test_saved_codebook" });
    ops.cast(ops.input("x", [2]), coarse);
    const data = JSON.parse(JSON.stringify(serializeGraph(graph)));
    const levelBytes = (levels) => ({ "bytes": Buffer.from(Float32Array.from(levels).buffer).toString("base64") });
    assert.deepEqual(data.dtypes, [{ "name": "test_saved_codebook", "bits": 2, "levels": levelBytes([-1, 0, 1]) }]);
    assert.equal(deserializeGraph(data).nodes.at(-1).outputs[0].dtype, "test_saved_codebook");

    // Read where the dtype does not exist yet: it is defined from the data.
    const renamed = JSON.parse(JSON.stringify(data).replaceAll("test_saved_codebook", "test_restored_codebook"));
    assert.equal(deserializeGraph(renamed).nodes.at(-1).outputs[0].dtype, "test_restored_codebook");
    assert.deepEqual(new gw.dtypes.Codebook({ "levels": [-1, 0, 1] }).levels, [-1, 0, 1]);
    // The same name with other levels is a different dtype, which is refused.
    const changed = structuredClone(data);
    changed.dtypes[0].levels = levelBytes([-1, 0, 2]);
    assert.throws(() => deserializeGraph(changed), /defines dtype "test_saved_codebook" differently/);
    changed.dtypes[0].levels = [-1, 0, 1];
    assert.throws(() => deserializeGraph(changed), /levels of dtype "test_saved_codebook" must be stored as \{ bytes \}/);
});

test("a codebook with a level of -0 survives JSON", () => {
    const { graph, ops } = newGraph();
    const signed = new gw.dtypes.Codebook({ "levels": [-1, -0, 1] });
    ops.constant([-0, 1], [2], signed);
    // In the same process, where the dtype exists already, and in another one, where it does not.
    const data = JSON.parse(JSON.stringify(serializeGraph(graph)));
    assert.equal(hashGraph(deserializeGraph(data)), hashGraph(graph));
    const elsewhere = JSON.parse(JSON.stringify(data).replaceAll(signed.name, "test_signed_codebook"));
    const restored = deserializeGraph(elsewhere);
    assert.ok(Object.is(getDType("test_signed_codebook").levels[1], -0));
    assert.ok(Object.is(restored.nodes[0].attrs.value[0], -0));
});

test("constants of packed dtypes are stored as their packed codes", () => {
    const { graph, ops } = newGraph();
    ops.constant([1, -2, 7], [3], "int4");
    ops.constant([NaN, -0, 0.5], [3], "fp8_e5m2");
    const data = JSON.parse(JSON.stringify(serializeGraph(graph)));
    const stored = data.nodes.map((node) => Buffer.from(node.attrs.value.bytes, "base64").length);
    // 3 codes of 4 bits fit in 2 bytes; 3 codes of 8 bits in 3, whatever array the dtype calculates in.
    assert.deepEqual(stored, [2, 3]);
    const restored = deserializeGraph(data);
    assert.deepEqual(Array.from(restored.nodes[0].attrs.value), [1, -2, 7]);
    const [nan, zero, half] = restored.nodes[1].attrs.value;
    assert.ok(Number.isNaN(nan) && Object.is(zero, -0) && half === 0.5);
    // Codes that do not fill the shape are refused.
    data.nodes[0].attrs.shape = [5];
    assert.throws(() => deserializeGraph(data), /5 elements of 4 bits need 3 bytes, but got 2/);
});

test("a graph saved with an older version of an op still loads", () => {
    const definition = { "name": "testVersioned", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x };
    defineOp({ ...definition, "version": 1 });
    const { graph, ops } = newGraph();
    graph.addNode("testVersioned", [ops.input("x", [2])]);
    const saved = serializeGraph(graph);
    defineOp({ ...definition, "version": 2, "dtype": () => "float64" });

    const restored = deserializeGraph(saved);
    assert.equal(restored.nodes.at(-1).version, 1);
    assert.equal(restored.nodes.at(-1).outputs[0].dtype, "float32");
    // New nodes use the newest version.
    assert.equal(graph.addNode("testVersioned", [graph.inputs.get("x")])[0].dtype, "float64");

    // Kernels are written for the newest version, so the old node cannot run, in either
    // executor. It says so before anything runs, instead of running the wrong kernel.
    const fetches = [restored.nodes.at(-1).outputs[0]];
    const feeds = { "x": new Tensor([1, 2], [2]) };
    const cannotRun = /uses version 1 of op "testVersioned", which cannot run: this version of GradWeaver runs version 2/;
    assert.throws(() => run(restored, { feeds, fetches }), cannotRun);
    assert.throws(() => buildProgram(restored, { fetches }), cannotRun);
    feeds.x.dispose();
});

test("data cannot smuggle anything into a graph", () => {
    const { graph, ops } = newGraph();
    graph.addVariable("weights", [2]);
    ops.mul(ops.input("x", [2]), ops.constant([1, 2]));
    const data = () => JSON.parse(JSON.stringify(serializeGraph(graph)));
    const broken = (change, pattern) => {
        const changed = data();
        change(changed);
        assert.throws(() => deserializeGraph(changed), pattern);
    };
    const constant = (changed) => changed.nodes.find((node) => node.op === "constant");

    for (const name of ["constructor", "toString", "__proto__", "hasOwnProperty"]) {
        broken((changed) => {
            changed.nodes.at(-1).op = name;
        }, /Unknown op/);
    }
    broken((changed) => {
        changed.nodes.at(-1).attrs = JSON.parse("{\"__proto__\": 1}");
    }, /has no attribute "__proto__"/);
    broken((changed) => {
        constant(changed).attrs.shape = [5];
    }, /needs 5 values, but the constant has 2/);
    broken((changed) => {
        constant(changed).attrs.shape = ["batch"];
    }, /cannot have a batch dimension/);
    broken((changed) => {
        constant(changed).attrs.value.bytes = constant(changed).attrs.value.bytes.slice(0, 8);
    }, /not a whole number of elements/);
    broken((changed) => {
        constant(changed).attrs.value = [1, 2];
    }, /must be stored as \{ bytes \}/);
    broken((changed) => {
        changed.variables[0].trainable = "yes";
    }, /"trainable" must be true or false/);
    broken((changed) => {
        changed.variables[0].dtype = { "name": "float32" };
    }, /the dtype and the master dtype must be stored as names/);
    broken((changed) => {
        delete changed.variables[0].masterDType;
    }, /the dtype and the master dtype must be stored as names/);
    // Master weights are for floats only.
    broken((changed) => {
        changed.variables[0].masterDType = "int32";
    }, /master weights are for floats/);
    broken((changed) => {
        changed.nodes.at(-1).scope = { "layer": 1 };
    }, /scope must be a string/);
    broken((changed) => {
        delete changed.nodes.at(-1).version;
    }, /has no op version/);
    assert.equal(Object.prototype.polluted, undefined);
});

test("classValue gives 0 for a NaN target, as for any target that names no class", async () => {
    const { graph, ops } = newGraph();
    const value = ops.classValue(ops.constant([1, 2, 4, 8, 16, 32], [2, 3]), ops.constant([NaN, 2], [2]));
    assert.deepEqual((await evaluate(graph, [value]))[0].values, [0, 32]);
});

test("maxPoolGrad gives g's dtype where x's gradient is of another, and fakeQuantize refuses codes float16 cannot hold", async () => {
    const { graph, ops } = newGraph();
    const x = ops.constant([1, 3, 2, 5], [1, 4, 1, 1]);
    const y = ops.maxPool(x, [2, 1], [2, 1]);
    const gradient = ops.maxPoolGrad(x, y, ops.constant(Float64Array.of(10, 20), [1, 2, 1, 1], "float64"), [2, 1], [2, 1]);
    assert.deepEqual((await evaluate(graph, [gradient]))[0], { "shape": [1, 4, 1, 1], "dtype": "float64", "values": [0, 10, 0, 20] });
    const halves = ops.input("h", [2, 2], "float16");
    assert.throws(() => ops.fakeQuantize(halves, "int32"), /fakeQuantize: float16 values have codes of 16 bits at most/);
    assert.equal(ops.fakeQuantize(halves, "int16").dtype, "float16");
});

test("ops.define() refuses outputs named twice or not at all, and several outputs without rules, before anything is defined", () => {
    const rules = { "inputs": ["x"], "shape": ([x]) => [x, x], "dtype": ([x]) => [x, x], "decompose": (ops, [x]) => [x, x] };
    assert.throws(() => gw.ops.define({ "name": "edgeCasesHalves", "outputs": ["low", "low"], ...rules }), /Op "edgeCasesHalves": "outputs" must name one output or more, each once/);
    assert.throws(() => gw.ops.define({ "name": "edgeCasesHalves", "outputs": [], ...rules }), /"outputs" must name one output or more/);
    assert.throws(() => gw.ops.define({ "name": "edgeCasesHalves", "outputs": ["low", "high"], "inputs": ["x"], "decompose": rules.decompose }), /"shape" and "dtype" rules are required/);
    // Nothing was left behind: the corrected definition is taken.
    gw.ops.define({ "name": "edgeCasesHalves", "outputs": ["low", "high"], ...rules });
});

test("an attribute that must be a finite number says so", () => {
    const { ops } = newGraph();
    assert.throws(() => ops.pad(ops.input("x", [2]), [1, 1], "constant", -Infinity), /attribute "value" must be of type number \(a finite one\)/);
});

test("the gradient through several slices of an axis without elements is empty, not an error", async () => {
    const { graph, ops } = newGraph();
    const x = ops.read(graph.addVariable("v", [0, 3]));
    const [a, b] = ops.split(x, 2, 0);
    const [gradient] = gradients(graph, ops, ops.add(ops.reduceSum(a), ops.reduceSum(b)), [x]);
    assert.deepEqual((await evaluate(graph, [gradient]))[0], { "shape": [0, 3], "dtype": "float32", "values": [] });
});
