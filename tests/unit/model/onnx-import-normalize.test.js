// The ONNX import's normalizations over groups of channels, each on a file made by hand against
// the formula in doubles: InstanceNormalization, GroupNormalization (per group, and per channel
// from opset 21), and a GroupNorm as PyTorch's exporter writes it (Reshape, InstanceNormalization,
// Reshape back, Mul, Add), after a convolution without a transpose, and its middle value read by
// another node. With them, what the files of diffusion models needed besides: `outputs` (the
// outputs a model gives, the nodes of the others not read), a shape with the batch compared with
// -1 (Expand as torch.expand writes it), and the transposition of a weight's values.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { neededNodes } from "../../../src/core/runtime/step.js";
import { INTERNALS } from "../../../src/model/model.js";
import { permuted } from "../../../src/model/onnx/import/weights.js";
import { attribute, onnxFile } from "../../helpers/onnx-files.js";

const values = (count, scale) => Float32Array.from({ "length": count }, (_, index) => Math.sin(index * scale + 1) * 2);
const EPSILON = 1e-3;

// x [batch, channels, ...sizes], normalized over each of `groups` groups of channels and the
// sizes, times scale plus bias per channel (in doubles).
function groupNormalized(x, [batch, channels, ...sizes], groups, scale, bias) {
    const area = sizes.reduce((a, b) => a * b, 1);
    const size = channels / groups * area;
    const result = new Float64Array(x.length);
    for (let start = 0; start < x.length; start += size) {
        const group = Array.from(x.subarray(start, start + size));
        const mean = group.reduce((a, b) => a + b, 0) / size;
        const variance = group.reduce((sum, value) => sum + (value - mean) ** 2, 0) / size;
        group.forEach((value, index) => {
            const channel = Math.floor((start + index) / area) % channels;
            result[start + index] = (value - mean) / Math.sqrt(variance + EPSILON) * scale[channel] + bias[channel];
        });
    }
    return batch * channels * area === x.length ? [...result] : null;
}

async function imported(build, { dims, outputDims, opset = 18, options = {} }) {
    const files = await onnxFile({ opset, "inputs": [{ "name": "x", "dtype": "float32", dims }], "outputs": [{ "name": "y", "dtype": "float32", "dims": outputDims ?? dims }], build });
    return gw.model.import(files["model.onnx"], options);
}

async function predicted(model, data, shape) {
    const input = new gw.data.Tensor(data, shape);
    const result = await model.predict(input);
    const numbers = [...await result.data()];
    [input, result].forEach((tensor) => tensor.dispose());
    await model.dispose();
    return numbers;
}

const close = (actual, expected, what) => {
    assert.equal(actual.length, expected.length, what);
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 2e-5, `${what}: ${value} for ${expected[index]} at ${index}`));
};

const epsilon = { "epsilon": attribute.float(EPSILON) };
const perChannel = (channels) => [Array.from({ "length": channels }, (_, index) => 0.5 + index / 4), Array.from({ "length": channels }, (_, index) => index / 8 - 0.3)];
const constants = (graph, lists) => lists.map((list) => graph.constant(Float32Array.from(list), [list.length], "float32"));

test("InstanceNormalization and GroupNormalization, per group and per channel, as their formula", async () => {
    const shape = [2, 6, 3, 4];
    const dims = ["batch", 6, 3, 4];
    const x = values(144, 0.37);
    const [scale, bias] = perChannel(6);
    const instance = await imported((graph) => graph.node("InstanceNormalization", ["x", ...constants(graph, [scale, bias])], epsilon, { "named": "y" }), { dims });
    close(await predicted(instance, x, shape), groupNormalized(x, shape, 6, scale, bias), "InstanceNormalization");
    // Opset 18: a scale and a bias per group; from 21 per channel.
    const perGroup = [[2, 2, 2, 0.5, 0.5, 0.5], [0.25, 0.25, 0.25, -1, -1, -1]];
    const grouped = await imported((graph) => graph.node("GroupNormalization", ["x", ...constants(graph, [[2, 0.5], [0.25, -1]])], { ...epsilon, "num_groups": attribute.int(2) }, { "named": "y" }), { dims });
    close(await predicted(grouped, x, shape), groupNormalized(x, shape, 2, ...perGroup), "GroupNormalization, opset 18");
    const later = await imported((graph) => graph.node("GroupNormalization", ["x", ...constants(graph, [scale, bias])], { ...epsilon, "num_groups": attribute.int(3) }, { "named": "y" }), { dims, "opset": 21 });
    close(await predicted(later, x, shape), groupNormalized(x, shape, 3, scale, bias), "GroupNormalization, opset 21");
    // A sequence [batch, channels, steps], and groups that do not divide the channels.
    const sequence = await imported((graph) => graph.node("InstanceNormalization", ["x", ...constants(graph, [scale, bias])], epsilon, { "named": "y" }), { "dims": ["batch", 6, 5] });
    close(await predicted(sequence, x.subarray(0, 60), [2, 6, 5]), groupNormalized(x.subarray(0, 60), [2, 6, 5], 6, scale, bias), "three dimensions");
    await assert.rejects(imported((graph) => graph.node("GroupNormalization", ["x", ...constants(graph, [[1, 1, 1, 1], [0, 0, 0, 0]])], { "num_groups": attribute.int(4) }, { "named": "y" }), { dims }),
        /splits 6 channels into 4 groups, which does not divide them/);
});

// A convolution of 1 x 1 that keeps its input (so that the value is carried channels last), then
// PyTorch's GroupNorm: Reshape to [0, groups, -1], InstanceNormalization of ones and zeros, Reshape
// to the shape before, Mul and Add by [channels, 1, 1]. `also` adds what else reads the middle.
function torchGroupNorm(groups, scale, bias, also = false) {
    return (graph) => {
        const kernel = graph.variable("conv.weight", [6, 6, 1, 1], "float32", async () => Float32Array.from({ "length": 36 }, (_, index) => Number(index % 7 === 0)));
        const image = graph.node("Conv", ["x", kernel]);
        const flat = graph.node("Reshape", [image, graph.int64([0, groups, -1])]);
        const ones = new Array(groups).fill(1);
        const normalized = graph.node("InstanceNormalization", [flat, ...constants(graph, [ones, ones.map(() => 0)])], epsilon);
        const back = graph.node("Reshape", [normalized, graph.node("Shape", [image])]);
        const weights = [scale, bias].map((list, index) => graph.variable(index === 0 ? "norm.weight" : "norm.bias", [6, 1, 1], "float32", async () => Float32Array.from(list)));
        const result = graph.node("Add", [graph.node("Mul", [back, weights[0]]), weights[1]], {}, also ? {} : { "named": "y" });
        if (also) {
            // The middle value [batch, groups, rest] summed over its last axis, added to every pixel.
            const sums = graph.node("ReduceSum", [normalized, graph.int64([2])], { "keepdims": attribute.int(1) });
            graph.node("Add", [result, graph.node("Reshape", [graph.node("ReduceSum", [sums, graph.int64([1])], { "keepdims": attribute.int(1) }), graph.int64([0, 1, 1, 1])])], {}, { "named": "y" });
        }
    };
}

test("a GroupNorm as PyTorch's exporter writes it, after a convolution: one normalize, no transpose", async () => {
    const shape = [2, 6, 3, 4];
    const x = values(144, 0.53);
    const [scale, bias] = perChannel(6);
    const expected = groupNormalized(x, shape, 3, scale, bias);
    const model = await imported(torchGroupNorm(3, scale, bias), { "dims": ["batch", 6, 3, 4] });
    const opsOf = (imported) => [...neededNodes(imported[INTERNALS]().built.predict.fetches, [])].map((node) => node.op);
    const ops = opsOf(model);
    assert.equal(ops.filter((op) => op === "normalize").length, 1);
    // The input to channels last and the result back; with `channels: "last"` the latter alone.
    assert.equal(ops.filter((op) => op === "transpose").length, 2, ops.join(" "));
    close(await predicted(model, x, shape), expected, "channels first");
    const last = await imported(torchGroupNorm(3, scale, bias), { "dims": ["batch", 6, 3, 4], "options": { "channels": "last" } });
    const lastOps = opsOf(last);
    assert.equal(lastOps.filter((op) => op === "transpose").length, 1, lastOps.join(" "));
    close(await predicted(last, permuted(x, shape, [0, 2, 3, 1]), [2, 3, 4, 6]), expected, "channels last");
    // The middle value read by another node too is the file's [batch, groups, rest].
    const also = await imported(torchGroupNorm(3, scale, bias, true), { "dims": ["batch", 6, 3, 4] });
    const plain = groupNormalized(x, shape, 3, new Array(6).fill(1), new Array(6).fill(0));
    const sums = [0, 1].map((sample) => plain.slice(sample * 72, sample * 72 + 72).reduce((a, b) => a + b, 0));
    close(await predicted(also, x, shape), expected.map((value, index) => value + sums[Math.floor(index / 72)]), "the middle value read");
});

test("outputs: the outputs a model gives, and the nodes of the others not read", async () => {
    const x = values(8, 0.9);
    // "rows" needs a Range over the batch, which is not read; "doubled" does not.
    const build = (graph) => {
        graph.node("Mul", ["x", graph.constant(new Float32Array([2]), [], "float32")], {}, { "named": "doubled" });
        graph.node("Neg", ["x"], {}, { "named": "negated" });
        const batch = graph.node("Gather", [graph.node("Shape", ["x"]), graph.int64([0], true)], { "axis": attribute.int(0) });
        graph.node("Range", [graph.int64([0], true), batch, graph.int64([1], true)], {}, { "named": "rows" });
    };
    const files = await onnxFile({
        "inputs": [{ "name": "x", "dtype": "float32", "dims": ["batch", 4] }],
        "outputs": [{ "name": "doubled", "dtype": "float32", "dims": ["batch", 4] }, { "name": "negated", "dtype": "float32", "dims": ["batch", 4] }, { "name": "rows", "dtype": "int64", "dims": ["batch"] }],
        build
    });
    await assert.rejects(gw.model.import(files["model.onnx"]), /node ".*" \(Range\) needs its start, limit and delta known/);
    const model = await gw.model.import(files["model.onnx"], { "outputs": ["negated", "doubled"] });
    const input = new gw.data.Tensor(x, [2, 4]);
    const [negated, doubled] = await model.predict([input]);
    close([...await negated.data()], [...x].map((value) => -value), "negated");
    close([...await doubled.data()], [...x].map((value) => 2 * value), "doubled");
    [input, negated, doubled].forEach((tensor) => tensor.dispose());
    await model.dispose();
    for (const outputs of [["missing"], [], "doubled", ["doubled", "doubled"]]) {
        await assert.rejects(gw.model.import(files["model.onnx"], { outputs }), /"outputs" lists outputs of the ONNX file by name, each once, and the file has "doubled", "negated", "rows"/);
    }
});

test("Expand to a shape with the batch, its -1 replaced as torch.expand's export does", async () => {
    // mask [1, 1, 3, 3] expanded to [batch, 1, 3, 3]: the shape through Equal(-1) and Where.
    const x = values(18, 0.7);
    const mask = [0, -5, -5, 0, 0, -5, 0, 0, 0];
    const model = await imported((graph) => {
        const batch = graph.node("Gather", [graph.node("Shape", ["x"]), graph.int64([0], true)], { "axis": attribute.int(0) });
        const shape = graph.node("Reshape", [graph.node("Concat", [graph.node("Unsqueeze", [batch, graph.int64([0])]), graph.int64([1, 3, -1])], { "axis": attribute.int(0) }), graph.int64([-1])]);
        const ones = graph.node("ConstantOfShape", [graph.node("Shape", [shape])], { "value": attribute.tensor({ "shape": [1], "dtype": "int64", "values": BigInt64Array.from([1n]) }) });
        const replaced = graph.node("Where", [graph.node("Equal", [shape, graph.node("Mul", [ones, graph.int64([-1], true)])]), ones, shape]);
        graph.node("Add", ["x", graph.node("Expand", [graph.constant(Float32Array.from(mask), [1, 1, 3, 3], "float32"), replaced])], {}, { "named": "y" });
    }, { "dims": ["batch", 1, 3, 3] });
    close(await predicted(model, x, [2, 1, 3, 3]), [...x].map((value, index) => value + mask[index % 9]), "x + mask");
});

test("a weight's values transposed: every permutation of a few shapes, as its definition", () => {
    const permutations = (count) => (count === 0 ? [[]] : permutations(count - 1).flatMap((rest) => Array.from({ "length": count }, (_, at) => [...rest.slice(0, at), count - 1, ...rest.slice(at)])));
    const stridesOf = (shape) => shape.map((_, axis) => shape.slice(axis + 1).reduce((a, b) => a * b, 1));
    for (const shape of [[2, 3], [2, 3, 4], [3, 1, 2, 5], [1, 4, 1, 3], [2, 2, 2, 2, 3], [7], [2, 0, 3]]) {
        const numbers = Int32Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, (_, index) => index);
        for (const permutation of permutations(shape.length)) {
            const target = permutation.map((axis) => shape[axis]);
            const expected = Array.from(numbers, (_, position) => {
                const index = stridesOf(target).map((stride, axis) => Math.floor(position / stride) % target[axis]);
                return index.reduce((sum, each, at) => sum + each * stridesOf(shape)[permutation[at]], 0);
            });
            assert.deepEqual([...permuted(numbers, shape, permutation)], expected, `${shape} by ${permutation}`);
        }
    }
});
