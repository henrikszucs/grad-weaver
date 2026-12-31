// Export to PyTorch: the safetensors file read back, the module's names and refusals, and (where
// a Python with torch and safetensors is found) models of every kind run in PyTorch against
// predict(), and rotary positions against Llama's rotation written in PyTorch. PyTorch is
// optional: the Python is .venvs/pytorch/'s, which npm run dependency makes, or GRADWEAVER_PYTHON
// (see python.js), and where none has torch and safetensors those tests are skipped (under
// GRADWEAVER_STRICT, as on CI, a test fails instead: strict.js).

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import gw from "../../src/index.js";
import { BATCH } from "../../src/core/graph/batch.js";
import { createBuilder } from "../../src/core/graph/builder.js";
import { Graph } from "../../src/core/graph/graph.js";
import { pythonModule } from "../../src/model/pytorch/module.js";
import { writeSafetensors } from "../../src/model/safetensors/index.js";
import { Names } from "../../src/model/pytorch/names.js";
import { Random } from "../../src/core/random.js";
import { rotated } from "../../src/layers/attention/rotary.js";
import { evaluate, newGraph } from "../helpers/helpers.js";
import { exportBytes } from "../helpers/models.js";
import { findPython } from "../helpers/python.js";
import { requireOnStrict } from "../helpers/strict.js";

const { Input, Dense } = gw.layers;

// The files of a PyTorch export: { "model.py": text, "model.safetensors": bytes }.
async function exported(model, options = {}) {
    const chunks = {};
    await model.export((chunk, file) => {
        (chunks[file] ??= []).push(chunk);
    }, { "format": "pytorch", ...options });
    const join = (parts) => {
        const bytes = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
        let offset = 0;
        for (const part of parts) {
            bytes.set(part, offset);
            offset += part.length;
        }
        return bytes;
    };
    return { "model.py": new TextDecoder().decode(join(chunks["model.py"])), "model.safetensors": join(chunks["model.safetensors"]) };
}

// The header and the bytes of each tensor of a safetensors file.
function readSafetensors(bytes) {
    const length = Number(new DataView(bytes.buffer, bytes.byteOffset).getBigUint64(0, true));
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + length)));
    const data = bytes.subarray(8 + length);
    const tensors = Object.fromEntries(Object.entries(header).filter(([key]) => key !== "__metadata__")
        .map(([key, { dtype, shape, "data_offsets": [begin, end] }]) => [key, { dtype, shape, "bytes": data.slice(begin, end) }]));
    return { length, "metadata": header.__metadata__, tensors };
}

const create = (inputs, outputs, extra = {}) => gw.model.create({
    inputs,
    outputs,
    "losses": outputs.map(() => new gw.losses.MeanSquaredError()),
    "optimizer": new gw.optimizers.Adam(),
    ...extra
});

// --- Without Python ---------------------------------------------------------------------------

test("a safetensors file: its header, padded to 8 bytes, and each tensor's bytes in order", async () => {
    const tensors = [
        { "key": "a.kernel", "dtype": "float32", "shape": [2, 2], "values": async () => Float32Array.of(1, -2, 0.5, -0) },
        { "key": "a.flags", "dtype": "bool", "shape": [3], "values": async () => Uint8Array.of(1, 0, 1) },
        { "key": "b.codes", "dtype": "int8", "shape": [2], "values": async () => Int8Array.of(-128, 127) },
        { "key": "b.half", "dtype": "float16", "shape": [1], "values": async () => Float16Array.of(1.5) },
        { "key": "b.brain", "dtype": "bfloat16", "shape": [2], "values": async () => Float32Array.of(1, -0.5) },
        { "key": "empty", "dtype": "float32", "shape": [0, 3], "values": async () => new Float32Array(0) }
    ];
    const chunks = [];
    for await (const chunk of writeSafetensors(tensors, { "format": "pt" })) {
        chunks.push(chunk);
    }
    const bytes = new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
    chunks.reduce((offset, chunk) => (bytes.set(chunk, offset), offset + chunk.length), 0);
    const file = readSafetensors(bytes);
    assert.equal(file.length % 8, 0);
    assert.deepEqual(file.metadata, { "format": "pt" });
    assert.deepEqual(Object.keys(file.tensors), ["a.kernel", "a.flags", "b.codes", "b.half", "b.brain", "empty"]);
    assert.deepEqual(file.tensors["a.kernel"].dtype, "F32");
    assert.deepEqual(Array.from(new Float32Array(file.tensors["a.kernel"].bytes.buffer)), [1, -2, 0.5, -0]);
    assert.deepEqual(file.tensors["a.flags"], { "dtype": "BOOL", "shape": [3], "bytes": Uint8Array.of(1, 0, 1) });
    assert.deepEqual(Array.from(new Int8Array(file.tensors["b.codes"].bytes.buffer)), [-128, 127]);
    assert.deepEqual(Array.from(new Float16Array(file.tensors["b.half"].bytes.buffer)), [1.5]);
    // bfloat16: the upper half of each float32.
    assert.deepEqual(Array.from(new Uint16Array(file.tensors["b.brain"].bytes.buffer)), [0x3f80, 0xbf00]);
    assert.deepEqual(file.tensors.empty, { "dtype": "F32", "shape": [0, 3], "bytes": new Uint8Array(0) });
});

test("Python names: identifiers, unique, and never one of Python's or nn.Module's own", () => {
    const names = new Names(["constants"]);
    assert.deepEqual(["dense_1", "my layer!", "2d", "_hidden", "eval", "class", "dense_1", "constants", ""].map((name) => names.take(name)),
        ["dense_1", "my_layer_", "x2d", "x_hidden", "eval_", "class_", "dense_1_2", "constants_2", "x"]);
});

test("export to PyTorch: model.py and model.safetensors, with one submodule per layer", async () => {
    const input = new Input({ "shape": [4], "name": "numbers" });
    const hidden = new Dense({ "units": 3, "activation": "relu", "name": "hidden" }).connect(input);
    const normal = new gw.layers.BatchNormalization({ "name": "normal" }).connect(hidden);
    const model = await create([input], [new Dense({ "units": 2, "name": "eval" }).connect(normal)]);
    const files = await exported(model);
    const source = files["model.py"];
    for (const line of ["class Model(nn.Module):", "    def forward(self, numbers):", "self.hidden.kernel = nn.Parameter(torch.empty((4, 3), dtype=torch.float32))",
        "self.normal.register_buffer(\"movingMean\", torch.empty((3,), dtype=torch.float32))", "self.eval_.kernel = nn.Parameter(", "def load(path=\"model.safetensors\"):"]) {
        assert.ok(source.includes(line), `model.py has: ${line}`);
    }
    // The keys of the weights are the module's: every weight of the inference pass, nothing else.
    const { tensors, metadata } = readSafetensors(files["model.safetensors"]);
    assert.deepEqual(Object.keys(tensors).sort(), ["eval_.bias", "eval_.kernel", "hidden.bias", "hidden.kernel", "normal.beta", "normal.gamma", "normal.movingMean", "normal.movingVariance"]);
    assert.equal(metadata.format, "pt");
    await assert.rejects(model.export(() => {}, { "format": "pytorch", "optimizer": true }), /a checkpoint \(optimizer: true\) is a GradWeaver file/);
    await assert.rejects(model.export(() => {}, { "format": "savedmodel" }), /"format" must be "gradweaver", "pytorch", "onnx", "keras" or "tfjs"/);
    await model.dispose();
});

test("export to PyTorch refuses what PyTorch has no dtype for", async () => {
    const input = new Input({ "shape": [4] });
    class Rounded extends gw.layers.Layer {
        call([x], ops) {
            return ops.cast(ops.cast(x, "float6_e3m2"), "float32");
        }
    }
    const model = await create([input], [new Rounded({ "name": "rounded" }).connect(new Dense({ "units": 2 }).connect(input))]);
    await assert.rejects(exported(model), /Exporting to PyTorch: PyTorch has no dtype float6_e3m2, which op "cast" gives \(layer "rounded"\)/);
    await model.dispose();
});

test("export to PyTorch refuses a model input in a dtype PyTorch lacks, by its name", async () => {
    const input = new Input({ "name": "narrow", "shape": [4], "dtype": "fp4_e2m1" });
    const model = await create([input], [new Dense({ "units": 2 }).connect(input)]);
    await assert.rejects(exported(model), /Exporting to PyTorch: PyTorch has no dtype fp4_e2m1, which model input "narrow" takes/);
    await model.dispose();
});

test("no layer name is written into model.py as it is: a line end in one starts no statement", async () => {
    // Every line of the module that holds the text the name tries to run: a comment, or nothing.
    const smuggled = (source) => source.split(/\r\n|\r|\n/).filter((line) => line.includes("os.system") && !/^\s*#/.test(line));
    const name = "d\n        import os; os.system(\"echo INJECTED\")\r        import os; os.system(\"echo AGAIN\")";
    // Such a name is refused where it is given.
    assert.throws(() => new Dense({ "units": 2, name }), /without control characters/);
    assert.throws(() => new Dense({ "units": 2 }).share({ "name": "a\u2028b" }), /without control characters/);

    // A scope that is in a graph all the same is written as one line of comment.
    const graph = new Graph();
    const ops = createBuilder(graph);
    const x = ops.input("input:x", [BATCH, 2], "float32");
    graph.scope = name;
    const y = ops.relu(x);
    graph.scope = null;
    const { source } = pythonModule(graph, ["input:x"], [y], "0");
    assert.match(source, /^ {8}# d\? {8}import os; os\.system\("echo INJECTED"\)\? {8}import os/m);
    assert.deepEqual(smuggled(source), []);

    // A model file made by hand, with such a scope: refused when it is loaded, or else exported
    // without a statement of its.
    const input = new Input({ "shape": [4] });
    const model = await create([input], [new Dense({ "name": "hidden", "units": 2 }).connect(input)]);
    const bytes = await exportBytes(model);
    await model.dispose();
    const length = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + length)));
    for (const node of header.graph.nodes) {
        node.scope = node.scope === "hidden" ? name : node.scope;
    }
    const text = new TextEncoder().encode(JSON.stringify(header));
    const file = new Uint8Array(12 + text.length + bytes.length - 12 - length);
    file.set(bytes.subarray(0, 8));
    new DataView(file.buffer).setUint32(8, text.length, true);
    file.set(text, 12);
    file.set(bytes.subarray(12 + length), 12 + text.length);
    const loaded = await gw.model.import(file).catch((error) => error);
    if (loaded instanceof Error) {
        assert.match(loaded.message, /scope|control character/);
    } else {
        assert.deepEqual(smuggled((await exported(loaded))["model.py"]), []);
        await loaded.dispose();
    }
});

// --- In PyTorch -------------------------------------------------------------------------------

const { "python": PYTHON, problem } = findPython(["torch", "safetensors"], "pytorch");
const skip = problem ?? false;
requireOnStrict("a Python with PyTorch and safetensors is here", problem);

// Runs the exported module on `inputs` ([values, shape, dtype]) in PyTorch, and checks that a
// backward pass reaches its parameters. Resolves to its outputs, flat, as numbers.
const RUN = `import json, sys
import torch
folder = sys.argv[1]
sys.path.insert(0, folder)
from model import load
model = load(folder + "/model.safetensors")
case = json.load(open(folder + "/case.json"))
inputs = [torch.tensor(values, dtype=getattr(torch, dtype)).reshape(shape) for values, shape, dtype in case["inputs"]]
outputs = model(*inputs)
outputs = outputs if isinstance(outputs, tuple) else (outputs,)
trained = [parameter for parameter in model.parameters()]
if trained and outputs[0].dtype.is_floating_point:
    sum(output.float().sum() for output in outputs if output.dtype.is_floating_point).backward()
    assert all(parameter.grad is not None for parameter in trained if parameter.requires_grad), "a parameter got no gradient"
print(json.dumps([output.detach().to(torch.float64).flatten().tolist() for output in outputs]))
`;

async function inPyTorch(model, inputs, options = {}) {
    const folder = mkdtempSync(join(tmpdir(), "gradweaver-pytorch-"));
    try {
        const files = await exported(model, options);
        writeFileSync(join(folder, "model.py"), files["model.py"]);
        writeFileSync(join(folder, "model.safetensors"), files["model.safetensors"]);
        writeFileSync(join(folder, "case.json"), JSON.stringify({ "inputs": inputs.map(([values, shape, dtype = "float32"]) => [Array.from(values), shape, dtype]) }));
        writeFileSync(join(folder, "run.py"), RUN);
        const run = spawnSync(PYTHON, [join(folder, "run.py"), folder], { "encoding": "utf8", "timeout": 120000 });
        assert.equal(run.status, 0, `PyTorch failed:\n${run.stderr}\n${files["model.py"]}`);
        return JSON.parse(run.stdout);
    } finally {
        rmSync(folder, { "recursive": true, "force": true });
    }
}

// predict() of GradWeaver, flat, one array per output.
async function predicted(model, inputs) {
    const tensors = inputs.map(([values, shape, dtype = "float32"]) => new gw.data.Tensor(values, shape, { dtype }));
    const outputs = await model.predict(tensors);
    const result = [];
    for (const output of outputs) {
        result.push(Array.from(await output.data()));
        output.dispose();
    }
    tensors.forEach((tensor) => tensor.dispose());
    return result;
}

async function agrees(model, inputs, { tolerance = 1e-5, options } = {}) {
    const [expected, actual] = [await predicted(model, inputs), await inPyTorch(model, inputs, options)];
    assert.equal(actual.length, expected.length);
    expected.forEach((values, output) => values.forEach((value, index) => {
        const difference = Math.abs(actual[output][index] - value);
        assert.ok(difference <= tolerance * Math.max(1, Math.abs(value)), `output ${output}[${index}]: PyTorch ${actual[output][index]}, GradWeaver ${value}`);
    }));
}

const numbers = (count, seed) => {
    const random = new Random(seed, "inputs");
    return Array.from({ "length": count }, () => random.normal());
};

// Trains a few steps on made-up data, so that weights and running averages are not their
// starting values.
async function trainBriefly(model, xShapes, yShapes, xDTypes = [], yDTypes = []) {
    const random = new Random(1, "brief");
    const dataset = new gw.data.Dataset(async () => ({
        "x": xShapes.map((shape, index) => new gw.data.Tensor(Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, () => (xDTypes[index] === "int32" ? random.below(5) : random.normal())), shape, { "dtype": xDTypes[index] ?? "float32" })),
        "y": yShapes.map((shape, index) => new gw.data.Tensor(Array.from({ "length": shape.reduce((a, b) => a * b, 1) }, () => random.normal()), shape, { "dtype": yDTypes[index] ?? "float32" }))
    }), { "batch": 4 });
    dataset.add(0, 1, 2, 3, 4, 5, 6, 7);
    await model.fit(dataset, { "epochs": 2 });
}

test("in PyTorch: Dense layers with every built-in activation", { skip }, async () => {
    const input = new Input({ "shape": [6] });
    let last = input;
    for (const activation of ["relu", "tanh", "gelu", "silu", "leakyRelu", "sigmoid", "linear"]) {
        last = new Dense({ "units": 5, activation }).connect(last);
    }
    const model = await create([input], [new Dense({ "units": 3, "activation": "softmax" }).connect(last)]);
    await trainBriefly(model, [[6]], [[3]]);
    await agrees(model, [[numbers(18, 1), [3, 6]]]);
    await model.dispose();
});

test("in PyTorch: Dense layers with the activations of composite ops and of erf", { skip }, async () => {
    const input = new Input({ "shape": [6] });
    let last = input;
    for (const activation of ["geluExact", "elu", "selu", "softplus", "softsign", "hardSigmoid", "hardSilu", "mish", "exp"]) {
        last = new Dense({ "units": 5, activation }).connect(last);
    }
    const model = await create([input], [new Dense({ "units": 3 }).connect(last)]);
    await trainBriefly(model, [[6]], [[3]]);
    await agrees(model, [[numbers(18, 5).map((value) => value * 3), [3, 6]]]);
    await model.dispose();
});

test("in PyTorch: the math ops, comparisons and logical ops, on floats and integers", { skip }, async () => {
    class MathOps extends gw.layers.Layer {
        call([y, ints], ops) {
            const positive = ops.add(ops.abs(y), 0.5);
            const floats = [
                ops.pow(positive, y), ops.pow(y, 3), ops.pow(y, 2), ops.sin(y), ops.cos(ops.mul(y, 20)), ops.erf(y), ops.log1p(positive), ops.expm1(y),
                ops.floor(ops.mul(y, 3)), ops.ceil(ops.mul(y, 3)), ops.round(ops.mul(y, 2)), ops.trunc(ops.mul(y, 3)), ops.sign(y),
                ops.mod(ops.mul(y, 5), 1.5), ops.mod(y, -0.75), ops.square(y), ops.reciprocal(positive), ops.rsqrt(positive),
                ops.clip(y, -0.5, 0.25), ops.logSigmoid(y), ops.elu(y, 0.5),
                // Halfway cases go to the even number.
                ops.round(ops.add(ops.mul(y, 0), ops.constant([0.5, 1.5, 2.5, -0.5, -2.5, 3.5], [6])))
            ];
            const flags = [
                ops.equal(ints, 2), ops.notEqual(ints, 2), ops.less(y, 0), ops.lessEqual(ints, 0), ops.greaterEqual(y, ops.cast(ints, "float32")),
                ops.logicalAnd(ops.greater(y, 0), ops.less(ints, 3)), ops.logicalOr(ops.greater(y, 1), ops.equal(ints, 0)),
                ops.logicalXor(ops.greater(y, 0), ops.greater(ints, 0)), ops.logicalNot(ops.greater(y, 0)),
                ops.isNaN(ops.log(y)), ops.isFinite(ops.div(1, ops.floor(y)))
            ];
            // By 0 (where ints is 2) and by negative numbers.
            const integers = [ops.mod(ints, ops.sub(ints, 2)), ops.mod(ints, -3), ops.sign(ints), ops.square(ints), ops.clip(ints, -1, 2), ops.round(ints)];
            const joined = (values, dtype) => ops.concat(values.map((value) => ops.cast(value, dtype)), 1);
            return [joined(floats, "float32"), joined(flags, "bool"), joined(integers, "int32")];
        }
    }
    const x = new Input({ "shape": [4] });
    const ints = new Input({ "shape": [6], "dtype": "int32" });
    const math = new MathOps().connect(new Dense({ "units": 6 }).connect(x), ints);
    const model = await create([x, ints], [0, 1, 2].map((index) => math.output(index)));
    await agrees(model, [[numbers(8, 6), [2, 4]], [[-5, -2, 0, 2, 3, 7, 4, -1, 2, -7, 1, 0], [2, 6], "int32"]]);
    await model.dispose();
});

test("in PyTorch: picking along an axis, by a list and by an index each, the largest by a list, padding and rearranging, on floats and integers", { skip }, async () => {
    class Arranged extends gw.layers.Layer {
        call([y, ints], ops) {
            const sequence = ops.reshape(y, [-1, 2, 3]);
            // Indices that name no slice: negative, and not below the axis's size.
            const picks = ops.constant([2, 0, -1, 2, 5], [5], "int32");
            const rearranged = (x) => [
                ops.indexSelect(x, picks, -1), ops.flip(x, x.shape.length === 3 ? [1, 2] : [1]), ops.roll(x, -4, -1),
                ...["constant", "reflect", "replicate", "circular"].map((mode) => ops.pad(x, x.shape.length === 3 ? [0, 0, 1, 2, 4, 1] : [0, 0, 4, 1], mode, 2)),
                ops.tile(x, x.shape.map((_, axis) => (axis === 0 ? 1 : axis + 1))), ops.repeat(x, 2, 1), ops.stack([x, ops.neg(x)], -1), ...ops.split(x, [1, x.shape[1] - 1], 1)
            ];
            // An index for every position, the integers' own: some name no position.
            const along = (x) => [ops.takeAlong(x, ints, 1), ops.addAlong(x, ints, 1, 4)];
            // The largest of the slices each index names, where -1 and 5 name none: the floats'
            // every place is named, the integers' third keeps their smallest.
            const largest = (x, size) => ops.indexMax(x, ops.constant([1, 0, 1, -1, 0, 5].slice(0, x.shape.at(-1)), [x.shape.at(-1)], "int32"), -1, size);
            const flat = (values, dtype) => ops.concat(values.map((value) => ops.cast(ops.reshape(value, [value.shape[0], -1]), dtype)), 1);
            return [flat([...rearranged(sequence), ...along(y), largest(sequence, 2)], "float32"), flat([...rearranged(ints), ops.oneHot(ints, 5, "int32"), ...along(ints), largest(ints, 3)], "int32")];
        }
    }
    const x = new Input({ "shape": [6] });
    const ints = new Input({ "shape": [6], "dtype": "int32" });
    const arranged = new Arranged().connect(new Dense({ "units": 6 }).connect(x), ints);
    const model = await create([x, ints], [0, 1].map((index) => arranged.output(index)));
    await agrees(model, [[numbers(12, 7), [2, 6]], [[-2, 0, 4, 1, 7, 3, 2, 2, -1, 0, 5, 1], [2, 6], "int32"]]);
    await model.dispose();
});

test("in PyTorch: einsum as torch.einsum: attention's products, \"...\", the batch dimension as columns, one operand, on floats and integers", { skip }, async () => {
    class Products extends gw.layers.Layer {
        call([y, ints], ops) {
            // [batch, 2, 3, 4]: two heads of three steps, against themselves and mixed back.
            const heads = ops.reshape(y, [-1, 2, 3, 4]);
            const scores = ops.einsum("bhqd,bhkd->bhqk", heads, heads);
            const mixed = ops.einsum("bhqk,bhkd->bqhd", scores, heads);
            const weights = ops.constant(numbers(20, 5), [5, 4], "float32");
            const projected = ops.einsum("...d,kd->...k", mixed, weights);
            const columns = ops.einsum("kb->bk", ops.einsum("kd,bd->kb", weights, ops.reduceSum(heads, [1, 2])));
            const table = ops.constant([1, -2, 0, 3, 2, -1, 4, 0, -3, 1, 1, 2], [6, 2], "int32");
            const flat = (values, dtype) => ops.concat(values.map((value) => ops.cast(ops.reshape(value, [value.shape[0], -1]), dtype)), 1);
            return [
                flat([scores, mixed, projected, columns, ops.einsum("bqhd->bd", mixed)], "float32"),
                flat([ops.einsum("bi,bj->bij", ints, ints), ops.einsum("bi,ij", ints, table), ops.einsum("bi->b", ints)], "int32")
            ];
        }
    }
    const x = new Input({ "shape": [24] });
    const ints = new Input({ "shape": [6], "dtype": "int32" });
    const products = new Products().connect(new Dense({ "units": 24 }).connect(x), ints);
    const model = await create([x, ints], [0, 1].map((index) => products.output(index)));
    await agrees(model, [[numbers(48, 7), [2, 24]], [[-2, 0, 4, 1, 7, 3, 2, 2, -1, 0, 5, 1], [2, 6], "int32"]]);
    await model.dispose();
});

test("in PyTorch: argMax, argSort, the top k, cumulativeSum and the reductions made of reduceMax, on floats with NaN and on integers with ties", { skip }, async () => {
    class Scanned extends gw.layers.Layer {
        call([y, ints], ops) {
            const sequence = ops.reshape(y, [-1, 2, 3]);
            // NaN where the value is above 1, which argMax and argMin find first, and the sorts put
            // above every number, by position.
            const holed = ops.select(ops.greater(sequence, 1), ops.constant(NaN, []), sequence);
            const whole = ops.reshape(ints, [-1, 2, 3]);
            const indices = (x) => [ops.argMax(x), ops.argMax(x, 1, true), ops.argMin(x, 2), ops.argMin(x, 1), ops.argSort(x, 2), ops.argSort(x, 1, true), ops.argTopK(x, 2, 2), ops.argTopK(x, 1, 1, false)];
            const sums = (x) => [...[[false, false], [true, false], [false, true], [true, true]].map(([exclusive, reverse]) => ops.cumulativeSum(x, 2, exclusive, reverse)), ops.cumulativeSum(x, 1)];
            const flat = (values, dtype) => ops.concat(values.map((value) => ops.cast(ops.reshape(value, [value.shape[0], -1]), dtype)), 1);
            return [
                flat([...sums(sequence), ops.reduceMin(sequence, [2]), ops.reduceMin(sequence, [1, 2], true), ops.logSumExp(sequence, [2]), ops.logSumExp(sequence, [1, 2], true), ops.sort(sequence, 2, true), ops.topK(sequence, 2, 2, false)], "float32"),
                flat([...indices(holed), ...indices(whole), ...sums(whole), ops.reduceMin(whole, [2]), ops.reduceAny(whole, [2]), ops.reduceAll(whole, [1]), ops.reduceAll(ops.greater(sequence, 0), [2])], "int32")
            ];
        }
    }
    const x = new Input({ "shape": [6] });
    const ints = new Input({ "shape": [6], "dtype": "int32" });
    const scanned = new Scanned().connect(new Dense({ "units": 6 }).connect(x), ints);
    const model = await create([x, ints], [0, 1].map((index) => scanned.output(index)));
    await agrees(model, [[numbers(12, 8), [2, 6]], [[-2, 0, 4, 1, 7, 3, 2, 2, -1, 0, 0, 1], [2, 6], "int32"]]);
    await model.dispose();
});

test("in PyTorch: convolution, pooling, batch normalization and dropout, channels last", { skip }, async () => {
    const image = new Input({ "shape": [9, 8, 3] });
    let x = new gw.layers.Conv2D({ "filters": 4, "kernelSize": 3, "strides": 2, "padding": "same", "activation": "relu" }).connect(image);
    x = new gw.layers.BatchNormalization().connect(x);
    x = new gw.layers.Conv2D({ "filters": 5, "kernelSize": [2, 3], "padding": "valid" }).connect(x);
    // [9, 8] -> [8, 8] (valid, 2 x 1), then pooled in windows of 2 x 2.
    const eight = new gw.layers.Conv2D({ "filters": 3, "kernelSize": [2, 1] }).connect(new gw.layers.Conv2D({ "filters": 3, "kernelSize": 3, "padding": "same" }).connect(image));
    const pooled = new gw.layers.MaxPooling2D().connect(new gw.layers.Conv2D({ "filters": 2, "kernelSize": 1 }).connect(eight));
    const averaged = new gw.layers.GlobalAveragePooling2D().connect(x);
    const flat = new gw.layers.Flatten().connect(new gw.layers.Dropout({ "rate": 0.5 }).connect(pooled));
    const joined = new gw.layers.Concatenate().connect(averaged, new Dense({ "units": 3 }).connect(flat));
    const model = await create([image], [new Dense({ "units": 2 }).connect(joined)]);
    await trainBriefly(model, [[9, 8, 3]], [[2]]);
    await agrees(model, [[numbers(2 * 9 * 8 * 3, 2), [2, 9, 8, 3]]], { "tolerance": 1e-4 });
    await model.dispose();
});

test("in PyTorch: padding as PyTorch's: by number, paddingMode, a transpose's, ceilMode and countPadding", { skip }, async () => {
    const L = gw.layers;
    // [9, 8] -> [5, 4] (strides 2, pads 1 and 2 down, 0 and 1 across), reflected, pooled to [3, 3]
    // with ceilMode, and spread to [6, 6] ((3 - 1) * 2 + 3 - 2 + 1).
    const image = new Input({ "shape": [9, 8, 3] });
    let x = new L.Conv2D({ "filters": 4, "kernelSize": 3, "strides": 2, "padding": [[1, 2], [0, 1]], "activation": "relu" }).connect(image);
    x = new L.Conv2D({ "filters": 4, "kernelSize": 3, "padding": 1, "paddingMode": "reflect" }).connect(x);
    x = new L.MaxPooling2D({ "poolSize": 3, "strides": 2, "padding": 1, "ceilMode": true }).connect(x);
    const spread = new L.Conv2DTranspose({ "filters": 2, "kernelSize": 3, "strides": 2, "padding": 1, "outputPadding": 1 }).connect(x);
    // [9, 8] -> [9, 10] (circular), averaged to [5, 6] with ceilMode, the padding counted.
    const wrapped = new L.Conv2D({ "filters": 2, "kernelSize": 3, "padding": [1, 2], "paddingMode": "circular" }).connect(image);
    const averaged = new L.AveragePooling2D({ "poolSize": 3, "strides": 2, "padding": 1, "ceilMode": true, "countPadding": true }).connect(wrapped);
    // [9] -> [10] (edges repeated), averaged to [5], the padding not counted.
    const sequence = new Input({ "shape": [9, 4] });
    const repeated = new L.Conv1D({ "filters": 3, "kernelSize": 3, "padding": [2, 1], "paddingMode": "replicate" }).connect(sequence);
    const steps = new L.AveragePooling1D({ "poolSize": 3, "strides": 2, "padding": [1, 0] }).connect(repeated);
    // [5, 6, 4] -> [3, 4, 4].
    const volume = new Input({ "shape": [5, 6, 4, 2] });
    const filtered = new L.Conv3D({ "filters": 2, "kernelSize": [1, 3, 3], "padding": [0, 1, 1] }).connect(volume);
    const pooled = new L.AveragePooling3D({ "poolSize": [2, 3, 2], "strides": [2, 2, 1], "padding": [[1, 0], 1, [0, 1]], "ceilMode": true, "countPadding": true }).connect(filtered);
    const model = await create([image, sequence, volume], [spread, averaged, steps, pooled]);
    await trainBriefly(model, [[9, 8, 3], [9, 4], [5, 6, 4, 2]], [[6, 6, 2], [5, 6, 2], [5, 3], [3, 4, 4, 2]]);
    await agrees(model, [[numbers(2 * 9 * 8 * 3, 14), [2, 9, 8, 3]], [numbers(2 * 9 * 4, 15), [2, 9, 4]], [numbers(2 * 5 * 6 * 4 * 2, 16), [2, 5, 6, 4, 2]]], { "tolerance": 1e-4 });
    await model.dispose();
});

test("in PyTorch: a Transformer block with token inputs, causal and padding masks", { skip }, async () => {
    const tokens = new Input({ "shape": [6], "dtype": "int32" });
    const embedded = new gw.layers.PositionEmbedding().connect(new gw.layers.Embedding({ "inputDim": 7, "outputDim": 8 }).connect(tokens));
    const mask = new gw.layers.PaddingMask().connect(tokens);
    const attended = new gw.layers.MultiHeadAttention({ "heads": 2, "keyDim": 4, "causal": true, "mask": true, "dropout": 0.1 }).connect(new gw.layers.LayerNormalization().connect(embedded), mask);
    const block = new gw.layers.Add().connect(embedded, attended);
    const scores = new Dense({ "units": 7 }).connect(new Dense({ "units": 16, "activation": "gelu" }).connect(new gw.layers.LayerNormalization().connect(block)));
    const model = await create([tokens], [scores]);
    await trainBriefly(model, [[6]], [[6, 7]], ["int32"]);
    // Token 0 is padding; 9 names no row of the embedding, which gives zeros in both.
    await agrees(model, [[[3, 1, 4, 1, 5, 0, 0, 0, 2, 6, 9, 0], [2, 6], "int32"]], { "tolerance": 1e-4 });
    await model.dispose();
});

test("in PyTorch: two inputs and two outputs, and ops from a layer of the user's own", { skip }, async () => {
    class Mixed extends gw.layers.Layer {
        call([sequence, numbers], ops) {
            // [batch, 3, 4]: rows merged with the batch dimension, a clipped product, the largest
            // of each row, a slice, a transposition, and the batch size as a value.
            const rows = ops.reshape(sequence, [-1, 4]);
            const clipped = ops.minimum(ops.maximum(ops.mul(rows, 2), -1), 1);
            const back = ops.reshape(clipped, [-1, 3, 4]);
            const largest = ops.reduceMax(back, [2]);
            const turned = ops.transpose(ops.slice(back, 2, 1, 2), [0, 2, 1]);
            const count = ops.cast(ops.dim(sequence, 0), "float32");
            const sum = ops.add(ops.reduceSum(turned, [1, 2]), ops.mul(ops.reduceMean(numbers, [1]), count));
            return [ops.add(largest, ops.reshape(sum, [-1, 1])), ops.select(ops.greater(numbers, 0), numbers, ops.exp(numbers))];
        }
    }
    const sequence = new Input({ "shape": [3, 4] });
    const values = new Input({ "shape": [5] });
    const mixed = new Mixed().connect(sequence, values);
    const model = await create([sequence, values], [mixed.output(0), mixed.output(1)]);
    await agrees(model, [[numbers(24, 3), [2, 3, 4]], [numbers(10, 4), [2, 5]]]);
    await model.dispose();
});

test("in PyTorch: quantized weights (int8 and int4), as codes and scales", { skip }, async () => {
    const input = new Input({ "shape": [8] });
    const model = await create([input], [new Dense({ "units": 3 }).connect(new Dense({ "units": 16, "activation": "relu" }).connect(input))]);
    await trainBriefly(model, [[8]], [[3]]);
    for (const quantize of ["int8", "int4"]) {
        // The quantized model in GradWeaver: saved and loaded again.
        const chunks = [];
        await model.export((chunk) => chunks.push(chunk), { quantize });
        const loaded = await gw.model.import((async function* source() {
            yield* chunks;
        })());
        await agrees(loaded, [[numbers(16, 5), [2, 8]]], { "options": { quantize } });
        await loaded.dispose();
    }
    await model.dispose();
});

test("in PyTorch: scaled weights (int8 and int4), trained through their rounding, as codes and scales", { skip }, async () => {
    const input = new Input({ "shape": [8] });
    const hidden = new Dense({ "name": "hidden", "units": 16, "activation": "relu" }).connect(input);
    const model = await create([input], [new Dense({ "name": "scores", "units": 3 }).connect(hidden)]);
    await trainBriefly(model, [[8]], [[3]]);
    // A plan with int8 and int4 kernels, fine-tuned.
    const scaled = await gw.precision.apply(model, { "weights": { "hidden/kernel": "int8", "scores/kernel": "int4" } });
    await trainBriefly(scaled, [[8]], [[3]]);
    await agrees(scaled, [[numbers(16, 5), [2, 8]]]);
    await scaled.dispose();
    await model.dispose();
});

// A Dense layer whose kernel has a dtype of its own (a narrow one keeps a float32 master).
class TypedDense extends gw.layers.Layer {
    constructor(options) {
        super(options);
        this.weightDType = options.weightDType;
    }

    build([shape]) {
        this.kernel = this.addVariable("kernel", [shape.at(-1), 4], { "dtype": this.weightDType, "initializer": new gw.initializers.HeNormal() });
    }

    call([x], ops) {
        return ops.tanh(ops.matmul(x, ops.read(this.kernel)));
    }
}

test("in PyTorch: narrow weights (float16, bfloat16, fp8) and float64", { skip }, async () => {
    for (const [dtype, tolerance] of [["float16", 1e-3], ["bfloat16", 1e-3], ["fp8_e4m3", 1e-3], ["float64", 1e-12]]) {
        const inputDType = dtype === "float64" ? "float64" : "float32";
        const input = new Input({ "shape": [6], "dtype": inputDType });
        const model = await create([input], [new TypedDense({ "weightDType": dtype }).connect(input)]);
        await trainBriefly(model, [[6]], [[4]], [inputDType], [inputDType]);
        await agrees(model, [[numbers(12, 6), [2, 6], inputDType]], { tolerance });
        await model.dispose();
    }
});

test("in PyTorch: a model made with a precision plan (fp8 and bfloat16 weights, float16 and fp8 layer outputs)", { skip }, async () => {
    const input = new Input({ "shape": [6] });
    const hidden = new Dense({ "name": "hidden", "units": 8, "activation": "relu" }).connect(input);
    const normal = new gw.layers.LayerNormalization({ "name": "normal" }).connect(hidden);
    const model = await create([input], [new Dense({ "name": "scores", "units": 4 }).connect(normal)]);
    await trainBriefly(model, [[6]], [[4]]);
    const applied = await gw.precision.apply(model, {
        "weights": { "hidden/kernel": "fp8_e4m3", "normal/gamma": "float16", "scores/kernel": "bfloat16" },
        "activations": { "hidden": "float16", "normal": "fp8_e5m2" }
    });
    await agrees(applied, [[numbers(12, 6), [2, 6]]], { "tolerance": 1e-3 });
    await applied.dispose();
    await model.dispose();
});

test("in PyTorch: the transposed convolution of a decoder", { skip }, async () => {
    // Images [4, 4, 3] made larger: the transposes of convolutions of [size] with 3 x 3 kernels
    // and strides 2. "valid" [10, 9]: the convolution never reached the last row of [10], so the
    // transposed one gives it zeros.
    class Upsample extends gw.layers.Layer {
        constructor(options) {
            super(options);
            this.size = options.size;
            this.padding = options.padding;
        }

        build([shape]) {
            this.kernel = this.addVariable("kernel", [3, 3, 2, shape[2]], { "initializer": new gw.initializers.HeNormal() });
        }

        call([x], ops) {
            return ops.conv2dTranspose(x, ops.read(this.kernel), this.size, [2, 2], this.padding);
        }
    }
    for (const [size, padding] of [[[7, 8], "same"], [[8, 7], "same"], [[9, 9], "valid"], [[10, 9], "valid"]]) {
        const image = new Input({ "shape": [4, 4, 3] });
        const model = await create([image], [new Upsample({ size, padding }).connect(image)]);
        await agrees(model, [[numbers(2 * 4 * 4 * 3, 7), [2, 4, 4, 3]]], { "tolerance": 1e-5 });
        await model.dispose();
    }
});

test("in PyTorch: dilated, grouped and padded convolutions, and their transposes", { skip }, async () => {
    // The ops with every setting, [strides, padding, dilations, groups, pads]: conv2d, or
    // conv2dTranspose to `size`, with a kernel [3, 2, channels / groups, 6].
    class Convolved extends gw.layers.Layer {
        constructor(options) {
            super(options);
            this.settings = options.settings;
            this.size = options.size ?? null;
        }

        build([shape]) {
            const groups = this.settings[3];
            const channels = this.size === null ? shape[2] / groups : 6 / groups;
            this.kernel = this.addVariable("kernel", [3, 2, channels, 6], { "initializer": new gw.initializers.HeNormal() });
        }

        call([x], ops) {
            const kernel = ops.read(this.kernel);
            return this.size === null ? ops.conv2d(x, kernel, ...this.settings) : ops.conv2dTranspose(x, kernel, this.size, ...this.settings);
        }
    }
    const image = new Input({ "shape": [9, 10, 6] });
    const outputs = [
        new gw.layers.Conv2D({ "filters": 4, "kernelSize": 3, "dilationRate": [2, 3], "padding": "same" }).connect(image),
        new gw.layers.Conv2D({ "filters": 6, "kernelSize": [3, 2], "strides": 2, "dilationRate": 2, "groups": 3, "padding": "same", "activation": "relu" }).connect(image),
        new gw.layers.Conv2D({ "filters": 12, "kernelSize": 3, "groups": 6 }).connect(image),
        new Convolved({ "settings": [[2, 1], "valid", [1, 2], 2, [2, 1, 3, 0]] }).connect(image)
    ];
    // Transposed: [4, 5] made [7, 11] by strides of 2 with pads, and [9, 10] by "same".
    const small = new Input({ "shape": [4, 5, 6] });
    outputs.push(
        new Convolved({ "settings": [[2, 2], "valid", [1, 2], 2, [1, 2, 0, 1]], "size": [7, 11] }).connect(small),
        new Convolved({ "settings": [[2, 2], "same", [1, 1], 3, null], "size": [8, 10] }).connect(small),
        new Convolved({ "settings": [[1, 1], "same", [2, 2], 6, null], "size": [4, 5] }).connect(small)
    );
    const model = await create([image, small], outputs);
    await agrees(model, [[numbers(2 * 9 * 10 * 6, 3), [2, 9, 10, 6]], [numbers(2 * 4 * 5 * 6, 4), [2, 4, 5, 6]]], { "tolerance": 1e-5 });
    await model.dispose();
});

test("in PyTorch: the 1-D, transposed, depthwise and separable convolution layers", { skip }, async () => {
    const L = gw.layers;
    const sequence = new Input({ "shape": [9, 4] });
    let x = new L.Conv1D({ "filters": 6, "kernelSize": 3, "padding": "causal", "dilationRate": 2, "activation": "relu" }).connect(sequence);
    x = new L.DepthwiseConv1D({ "kernelSize": 2, "padding": "same", "depthMultiplier": 2 }).connect(x);
    x = new L.SeparableConv1D({ "filters": 4, "kernelSize": 3, "strides": 2, "padding": "same", "activation": "relu" }).connect(x);
    const steps = new L.Conv1DTranspose({ "filters": 3, "kernelSize": 3, "strides": 2, "outputPadding": 1 }).connect(x);
    const image = new Input({ "shape": [7, 6, 3] });
    let y = new L.DepthwiseConv2D({ "kernelSize": 3, "strides": 2, "padding": "same", "depthMultiplier": 2, "activation": "relu" }).connect(image);
    y = new L.SeparableConv2D({ "filters": 4, "kernelSize": [3, 2], "padding": "same", "dilationRate": [2, 1] }).connect(y);
    const pixels = new L.Conv2DTranspose({ "filters": 2, "kernelSize": [3, 4], "strides": 2, "padding": "same", "outputPadding": [0, 1] }).connect(y);
    const model = await create([sequence, image], [steps, pixels]);
    // [9] -> [5] (strides 2) -> [12] ((5 - 1) * 2 + 3 + 1); [7, 6] -> [4, 3] -> [7, 5] (Keras's
    // "same" with output padding: (4 - 1) * 2 + 3 % 2 + 0 by (3 - 1) * 2 + 4 % 2 + 1).
    await trainBriefly(model, [[9, 4], [7, 6, 3]], [[12, 3], [7, 5, 2]]);
    await agrees(model, [[numbers(2 * 9 * 4, 12), [2, 9, 4]], [numbers(2 * 7 * 6 * 3, 13), [2, 7, 6, 3]]], { "tolerance": 1e-4 });
    await model.dispose();
});

test("in PyTorch: the 3-D convolution layers, and conv3d and its transpose with every setting", { skip }, async () => {
    const L = gw.layers;
    // conv3d, or conv3dTranspose to `size`, with [strides, padding, dilations, groups, pads] and a
    // kernel [2, 3, 2, channels / groups, 4].
    class Convolved extends gw.layers.Layer {
        constructor(options) {
            super(options);
            this.settings = options.settings;
            this.size = options.size ?? null;
        }

        build([shape]) {
            const groups = this.settings[3];
            this.kernel = this.addVariable("kernel", [2, 3, 2, (this.size === null ? shape[3] : 4) / groups, 4], { "initializer": new gw.initializers.HeNormal() });
        }

        call([x], ops) {
            const kernel = ops.read(this.kernel);
            return this.size === null ? ops.conv3d(x, kernel, ...this.settings) : ops.conv3dTranspose(x, kernel, this.size, ...this.settings);
        }
    }
    const clip = new Input({ "shape": [5, 6, 5, 4] });
    const encoded = new L.Conv3D({ "filters": 4, "kernelSize": [3, 3, 2], "strides": [2, 1, 2], "padding": "same", "dilationRate": [1, 2, 1], "groups": 2, "activation": "relu" }).connect(clip);
    const decoded = new L.Conv3DTranspose({ "filters": 2, "kernelSize": 3, "strides": 2, "padding": "same", "outputPadding": [0, 1, 1] }).connect(encoded);
    const padded = new Convolved({ "settings": [[2, 1, 2], "valid", [2, 1, 1], 2, [1, 2, 0, 1, 1, 0]] }).connect(clip);
    // The transpose of a convolution of [5, 6, 5] with those settings, back to [5, 6, 5].
    const spread = new Convolved({ "settings": [[2, 1, 2], "valid", [2, 1, 1], 2, [1, 2, 0, 1, 1, 0]], "size": [5, 6, 5] }).connect(padded);
    const model = await create([clip], [decoded, padded, spread]);
    await agrees(model, [[numbers(2 * 5 * 6 * 5 * 4, 14), [2, 5, 6, 5, 4]]], { "tolerance": 1e-4 });
    await model.dispose();
});

test("in PyTorch: the pooling layers in 1-D to 3-D, and maxPool and avgPool of integers and bools", { skip }, async () => {
    const L = gw.layers;
    const flat = (layer) => new L.Flatten().connect(layer);
    const sequence = new Input({ "shape": [7, 3] });
    const steps = new Dense({ "units": 3 }).connect(sequence);
    const image = new Input({ "shape": [6, 5, 3] });
    const volume = new Input({ "shape": [5, 4, 5, 2] });
    const pooled = new L.Concatenate().connect(...[
        new L.MaxPooling1D({ "poolSize": 3, "strides": 2, "padding": "same" }).connect(steps),
        new L.AveragePooling1D({ "poolSize": 3, "strides": 1, "padding": "same" }).connect(steps),
        new L.GlobalMaxPooling1D({ "keepDims": true }).connect(steps),
        new L.MaxPooling2D({ "poolSize": [3, 2], "strides": [2, 1], "padding": "same" }).connect(image),
        new L.AveragePooling2D({ "poolSize": 3, "strides": 2, "padding": "same" }).connect(image),
        new L.AveragePooling2D({ "poolSize": [2, 3] }).connect(image),
        new L.MaxPooling3D({ "poolSize": [2, 3, 2], "strides": [1, 2, 2], "padding": "same" }).connect(volume),
        new L.AveragePooling3D({ "poolSize": 3, "strides": 2, "padding": "same" }).connect(volume),
        new L.GlobalAveragePooling3D({ "keepDims": true }).connect(volume)
    ].map(flat));
    // Integers, whose padding is the smallest int32, and bools, whose largest is "any".
    class Pooled extends gw.layers.Layer {
        call([ints], ops) {
            const rows = (value) => ops.reshape(value, [value.shape[0], -1]);
            return [
                ops.concat([ops.maxPool(ints, [3], [2], "same"), ops.maxPool(ints, [2], [1])].map(rows), 1),
                rows(ops.maxPool(ops.greater(ints, 2), [3], [1], "same")),
                rows(ops.avgPool(ints, [4], [3], "same"))
            ];
        }
    }
    const ints = new Input({ "shape": [7, 2], "dtype": "int32" });
    const integers = new Pooled().connect(ints);
    const model = await create([sequence, image, volume, ints], [pooled, ...[0, 1, 2].map((index) => integers.output(index))]);
    const smallest = -(2 ** 31);
    await agrees(model, [
        [numbers(2 * 7 * 3, 15), [2, 7, 3]],
        [numbers(2 * 6 * 5 * 3, 16), [2, 6, 5, 3]],
        [numbers(2 * 5 * 4 * 5 * 2, 17), [2, 5, 4, 5, 2]],
        [[smallest, 3, 5, -1, smallest, smallest, 2, 7, 0, 4, smallest, 1, 9, -6, 3, 3, smallest, 2, 8, 1, 0, -4, 6, smallest, 5, 5, 1, 2], [2, 7, 2], "int32"]
    ], { "tolerance": 1e-5 });
    await model.dispose();
});

test("in PyTorch: Resize with every filter, SpaceToDepth, DepthToSpace, Cropping and ZeroPadding, and resample of integers", { skip }, async () => {
    const L = gw.layers;
    const flat = (layer) => new L.Flatten().connect(layer);
    const sequence = new Input({ "shape": [7, 3] });
    const image = new Input({ "shape": [6, 5, 4] });
    const volume = new Input({ "shape": [4, 3, 5, 2] });
    const layers = [
        ...["nearest", "linear", "cubic", "lanczos3", "lanczos5", "area"].flatMap((method) => [
            new L.Resize({ "size": [9, 3], method }).connect(image),
            new L.Resize({ "scale": 0.5, method, "antialias": false }).connect(image)
        ]),
        new L.Resize({ "size": 12, "method": "cubic" }).connect(sequence),
        new L.Resize({ "scale": [2, 1.5, 0.5], "method": "lanczos3" }).connect(volume),
        new L.DepthToSpace({ "blockSize": 2 }).connect(new L.SpaceToDepth({ "blockSize": 2 }).connect(new L.Cropping2D({ "cropping": [[0, 0], [1, 0]] }).connect(image))),
        new L.DepthToSpace({ "blockSize": 2 }).connect(image),
        new L.Cropping1D({ "cropping": [2, 1] }).connect(sequence),
        new L.Cropping3D().connect(volume),
        new L.ZeroPadding1D({ "padding": [1, 3] }).connect(sequence),
        new L.ZeroPadding2D().connect(image),
        new L.ZeroPadding3D({ "padding": [[1, 0], [0, 2], [1, 1]] }).connect(volume)
    ];
    // Nearest copies integers, and the other filters give float32.
    class Resampled extends gw.layers.Layer {
        call([ints], ops) {
            const rows = (value) => ops.reshape(value, [value.shape[0], -1]);
            return [rows(ops.resample(ints, 1, 11, "nearest")), rows(ops.resample(ints, 1, 3, "area"))];
        }
    }
    const ints = new Input({ "shape": [7, 2], "dtype": "int32" });
    const resampled = new Resampled().connect(ints);
    const model = await create([sequence, image, volume, ints], [new L.Concatenate().connect(...layers.map(flat)), resampled.output(0), resampled.output(1)]);
    await agrees(model, [
        [numbers(2 * 7 * 3, 18), [2, 7, 3]],
        [numbers(2 * 6 * 5 * 4, 19), [2, 6, 5, 4]],
        [numbers(2 * 4 * 3 * 5 * 2, 20), [2, 4, 3, 5, 2]],
        [[3, 5, -1, 2, 7, 0, 4, 1, 9, -6, 3, 3, 2, 8, 1, 0, -4, 6, 5, 5, 1, 2, 7, 7, -2, 0, 3, 1], [2, 7, 2], "int32"]
    ], { "tolerance": 1e-5 });
    await model.dispose();
});

test("in PyTorch: a shared layer reads one set of weights", { skip }, async () => {
    const input = new Input({ "shape": [5] });
    const shared = new Dense({ "units": 5, "activation": "tanh", "name": "shared" });
    const once = shared.connect(input);
    const twice = shared.share({ "name": "again" }).connect(once);
    const model = await create([input], [twice]);
    await trainBriefly(model, [[5]], [[5]]);
    const source = (await exported(model))["model.py"];
    assert.equal(source.match(/self\.shared = nn\.Module\(\)/g).length, 1);
    assert.equal(source.match(/torch\.matmul\([^,]+, self\.shared\.kernel\)/g).length, 2);
    await agrees(model, [[numbers(10, 8), [2, 5]]]);
    await model.dispose();
});

test("in PyTorch: the reshaping, merging, activation and normalization layers", { skip }, async () => {
    const L = gw.layers;
    const steps = new Input({ "shape": [3, 4] });
    const flat = new Input({ "shape": [4] });
    let x = new L.PReLU({ "sharedAxes": [1] }).connect(new Dense({ "units": 6 }).connect(steps));
    x = new L.GroupNormalization({ "groups": 2 }).connect(new L.SpatialDropout1D({ "rate": 0.5 }).connect(x));
    x = new L.Reshape({ "targetShape": [-1] }).connect(new L.Permute({ "dims": [2, 1] }).connect(x));
    x = new L.ReLU({ "maxValue": 2, "negativeSlope": 0.1, "threshold": 0.2 }).connect(new Dense({ "units": 4 }).connect(x));
    x = new L.RMSNormalization().connect(new L.GaussianNoise({ "stddev": 0.5 }).connect(x));
    const other = new L.ELU({ "alpha": 0.5 }).connect(new Dense({ "units": 4 }).connect(flat));
    const merged = [
        new L.Subtract().connect(x, other), new L.Multiply().connect(x, other, flat), new L.Average().connect(x, other),
        new L.Maximum().connect(x, other), new L.Minimum().connect(x, other), new L.Dot({ "axes": 1, "normalize": true }).connect(x, other)
    ];
    let y = new L.LeakyReLU().connect(new L.Concatenate().connect(...merged));
    y = new L.UnitNormalization().connect(new L.AlphaDropout({ "rate": 0.2 }).connect(new L.GaussianDropout({ "rate": 0.2 }).connect(y)));
    const repeated = new L.RepeatVector({ "n": 3 }).connect(new Dense({ "units": 4, "activation": "selu" }).connect(y));
    const product = new L.Dot({ "axes": [2, 2] }).connect(repeated, steps);
    const scores = new L.Softmax().connect(new L.Activation({ "activation": "tanh" }).connect(new L.Flatten().connect(product)));
    const model = await create([steps, flat], [scores]);
    await trainBriefly(model, [[3, 4], [4]], [[9]]);
    await agrees(model, [[numbers(24, 9), [2, 3, 4]], [numbers(8, 10), [2, 4]]], { "tolerance": 1e-4 });
    await model.dispose();
});

test("in PyTorch: TimeDistributed, its layer's weights a submodule of its own", { skip }, async () => {
    const video = new Input({ "shape": [2, 5, 5, 1] });
    const frames = new gw.layers.TimeDistributed({ "name": "frames", "layer": new gw.layers.Conv2D({ "name": "conv", "filters": 3, "kernelSize": 3, "activation": "relu" }) }).connect(video);
    const pooled = new gw.layers.TimeDistributed({ "layer": new gw.layers.GlobalMaxPooling2D() }).connect(frames);
    const model = await create([video], [new gw.layers.TimeDistributed({ "name": "head", "layer": new Dense({ "name": "dense", "units": 2 }) }).connect(pooled)]);
    await trainBriefly(model, [[2, 5, 5, 1]], [[2, 2]]);
    const source = (await exported(model))["model.py"];
    for (const line of ["self.frames.conv = nn.Module()", "self.frames.conv.kernel = nn.Parameter", "self.head.dense.bias = nn.Parameter"]) {
        assert.ok(source.includes(line), line);
    }
    await agrees(model, [[numbers(100, 11), [2, 2, 5, 5, 1]]], { "tolerance": 1e-4 });
    await model.dispose();
});

test("in PyTorch: a model inside another (gw.layers.Nested), its layers submodules of the layer's, nested twice too", { skip }, async () => {
    const L = gw.layers;
    const image = new Input({ "shape": [6, 6, 2] });
    const features = new L.BatchNormalization({ "name": "norm" }).connect(new L.Conv2D({ "name": "conv", "filters": 3, "kernelSize": 3, "activation": "relu" }).connect(image));
    const held = await create([image], [new Dense({ "name": "dense", "units": 4 }).connect(new L.Flatten({ "name": "flat" }).connect(features))]);
    await trainBriefly(held, [[6, 6, 2]], [[4]]);
    const again = new Input({ "shape": [6, 6, 2] });
    const outer = await create([again], [new Dense({ "name": "head", "units": 2 }).connect(new L.Nested({ "name": "backbone", "model": held, "trainable": false }).connect(again))]);
    await trainBriefly(outer, [[6, 6, 2]], [[2]]);
    const source = (await exported(outer))["model.py"];
    for (const line of ["self.backbone = nn.Module()", "self.backbone.conv = nn.Module()", "self.backbone.norm.register_buffer(\"movingMean\"", "self.head.kernel = nn.Parameter"]) {
        assert.ok(source.includes(line), line);
    }
    await agrees(outer, [[numbers(144, 12), [2, 6, 6, 2]]], { "tolerance": 1e-4 });
    const third = new Input({ "shape": [6, 6, 2] });
    const twice = await create([third], [new L.Nested({ "name": "whole", "model": outer }).connect(third)]);
    assert.ok((await exported(twice))["model.py"].includes("self.whole.backbone.conv.kernel = nn.Parameter"));
    await agrees(twice, [[numbers(144, 13), [2, 6, 6, 2]]], { "tolerance": 1e-4 });
    await Promise.all([held.dispose(), outer.dispose(), twice.dispose()]);
});

test("in PyTorch: recurrent layers both ways, with a padding mask, their weights submodules of their own", { skip }, async () => {
    const L = gw.layers;
    const tokens = new Input({ "shape": [5], "dtype": "int32" });
    const embedded = new L.Embedding({ "inputDim": 6, "outputDim": 4 }).connect(tokens);
    const allowed = new L.PaddingMask().connect(tokens);
    const both = new L.Bidirectional({ "name": "bi", "layer": new L.LSTM({ "name": "enc", "units": 3, "returnSequences": true, "mask": true }) }).connect(embedded, allowed);
    const backwards = new L.GRU({ "units": 3, "returnSequences": true, "goBackwards": true, "resetAfter": false }).connect(both);
    const last = new L.SimpleRNN({ "units": 2, "mask": true }).connect(new L.GRU({ "units": 3, "returnSequences": true }).connect(backwards), allowed);
    const model = await create([tokens], [new Dense({ "units": 2 }).connect(last)]);
    await trainBriefly(model, [[5]], [[2]], ["int32"]);
    const source = (await exported(model))["model.py"];
    for (const line of ["self.bi.forward_enc = nn.Module()", "self.bi.backward_enc.recurrentKernel = nn.Parameter"]) {
        assert.ok(source.includes(line), line);
    }
    await agrees(model, [[[1, 2, 3, 0, 0, 4, 5, 1, 2, 3, 0, 0, 0, 0, 0], [3, 5], "int32"]], { "tolerance": 1e-4 });
    await model.dispose();
});

test("in PyTorch: Attention scored both ways, AdditiveAttention and GroupQueryAttention, with masks", { skip }, async () => {
    const L = gw.layers;
    const tokens = new Input({ "shape": [5], "dtype": "int32" });
    const embedded = new L.Embedding({ "inputDim": 6, "outputDim": 4 }).connect(tokens);
    const allowed = new L.PaddingMask().connect(tokens);
    const parts = [
        new L.Attention({ "name": "dot", "useScale": true, "causal": true }).connect(embedded),
        new L.Attention({ "scoreMode": "concat", "useScale": true, "mask": true, "dropout": 0.2 }).connect(embedded, embedded, embedded, allowed),
        new L.AdditiveAttention({ "mask": true }).connect(embedded, allowed),
        new L.GroupQueryAttention({ "name": "gqa", "headDim": 2, "queryHeads": 4, "keyValueHeads": 2, "causal": true, "mask": true }).connect(embedded, allowed)
    ];
    const model = await create([tokens], [new Dense({ "units": 2 }).connect(new L.Concatenate().connect(...parts))]);
    await trainBriefly(model, [[5]], [[5, 2]], ["int32"]);
    const source = (await exported(model))["model.py"];
    // The trained number of a scale: a parameter of no dimensions, as in Keras.
    for (const line of ["self.dot.scale = nn.Parameter", "self.gqa.key.kernel = nn.Parameter"]) {
        assert.ok(source.includes(line), line);
    }
    await agrees(model, [[[1, 2, 3, 0, 0, 4, 5, 1, 2, 3, 0, 0, 0, 2, 1], [3, 5], "int32"]], { "tolerance": 1e-4 });
    await model.dispose();
});

// Hugging Face's Llama (transformers' LlamaRotaryEmbedding and apply_rotary_pos_emb), on values
// [batch, length, heads, size] of a case { x, shape, base } read from stdin.
const LLAMA_ROTATION = `import json, sys
import torch
case = json.load(sys.stdin)
x = torch.tensor(case["x"], dtype=torch.float32).reshape(case["shape"]).transpose(1, 2)
dim = x.shape[-1]
inv_freq = 1.0 / (case["base"] ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
position_ids = torch.arange(x.shape[2])[None, :].float()
freqs = (inv_freq[None, :, None].float().expand(1, -1, 1) @ position_ids[:, None, :]).transpose(1, 2)
emb = torch.cat((freqs, freqs), dim=-1)
cos, sin = emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)
embedded = (x * cos) + (rotate_half(x) * sin)
print(json.dumps(embedded.transpose(1, 2).double().flatten().tolist()))
`;

test("in PyTorch: rotary positions are Llama's rotation, and a model with them and a tied output layer runs", { skip }, async () => {
    for (const [shape, base] of [[[2, 48, 3, 8], 10000], [[1, 5, 2, 2], 100]]) {
        const x = numbers(shape.reduce((a, b) => a * b), 21);
        const { graph, ops } = newGraph();
        const [ours] = await evaluate(graph, [rotated(ops, ops.input("x", shape, "float32"), { base })], { "feeds": { "x": [x, shape] } });
        const run = spawnSync(PYTHON, ["-c", LLAMA_ROTATION], { "encoding": "utf8", "timeout": 120000, "input": JSON.stringify({ x, shape, base }) });
        assert.equal(run.status, 0, `PyTorch failed:\n${run.stderr}`);
        const theirs = JSON.parse(run.stdout);
        ours.values.forEach((value, index) => assert.ok(Math.abs(value - theirs[index]) <= 1e-4, `[${index}]: Llama's ${theirs[index]}, ours ${value}`));
    }
    const L = gw.layers;
    const tokens = new Input({ "shape": [6], "dtype": "int32" });
    const table = new L.Embedding({ "name": "wte", "inputDim": 7, "outputDim": 8 });
    const embedded = table.connect(tokens);
    const attended = new L.MultiHeadAttention({ "heads": 2, "keyDim": 4, "causal": true, "rotary": true }).connect(embedded);
    const grouped = new L.GroupQueryAttention({ "headDim": 2, "queryHeads": 4, "keyValueHeads": 2, "causal": true, "rotary": { "base": 50 } }).connect(new L.Add().connect(embedded, attended));
    const scores = new Dense({ "name": "head", "units": 7, "tiedTo": table, "useBias": false }).connect(new L.RMSNormalization().connect(grouped));
    const model = await create([tokens], [scores]);
    await trainBriefly(model, [[6]], [[6, 7]], ["int32"]);
    const source = (await exported(model))["model.py"];
    // One parameter for both uses of the table.
    assert.ok(source.includes("self.wte.embeddings = nn.Parameter") && !source.includes("self.head"), source);
    await agrees(model, [[[3, 1, 4, 1, 5, 0, 6, 0, 2, 6, 2, 0], [2, 6], "int32"]], { "tolerance": 1e-4 });
    await model.dispose();
});
