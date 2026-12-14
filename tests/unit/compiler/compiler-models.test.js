// Whole models compiled for the CPU backend: training steps, classifiers, convolutional networks,
// sequences and Transformer blocks train exactly like the interpreter; model.plan(), compile
// options, diagnostics, master weights of narrow weights, and errors of compiling.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import "../../../src/backend/js/index.js";
import { fuse } from "../../../src/core/compiler/fusion.js";
import { buildProgram } from "../../../src/core/compiler/program/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { deserializeGraph, serializeGraph } from "../../../src/core/graph/serialize.js";
import { Random } from "../../../src/core/random.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { buildModel, LEARNING_RATE, RANDOM_STEP } from "../../../src/model/build/index.js";
import { assertClose, CPU, cpuKernel } from "../../helpers/helpers.js";

const { Dataset } = gw.data;

const device = await CPU.module.createDevice({ "resource": "test-device" });
const options = (extra = {}) => ({ "backend": CPU.name, device, ...extra });

// --- Whole models -----------------------------------------------------------------------------

test("a training step compiles to few units, and trains exactly like the interpreter", async () => {
    const input = new gw.layers.Input({ "shape": [6] });
    const hidden = new gw.layers.Dense({ "units": 5, "activation": "relu" }).connect(input);
    const output = new gw.layers.Dense({ "units": 3 }).connect(hidden);
    const built = buildModel({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "metrics": [new gw.metrics.PSNR()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01, "clipNorm": 1 })
    });
    const { graph, train } = built;

    const needed = graph.nodes.length;
    const plain = buildProgram(graph, train);
    const fused = fuse(plain, () => true);
    assert.ok(plain.instructions.length < needed * 0.6, `${needed} nodes -> ${plain.instructions.length} instructions`);
    assert.ok(fused.instructions.length < plain.instructions.length * 0.5, `${plain.instructions.length} instructions -> ${fused.instructions.length} units`);

    const random = new Random(8, "training");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 25; step++) {
        const batch = step % 3 === 2 ? 3 : 8;   // a smaller batch now and then
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 6 }, () => random.normal()), [batch, 6]),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 3 }, () => random.normal()), [batch, 3]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        assert.deepEqual(actual[0][VALUES], expected[0][VALUES], `loss at step ${step}`);
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
});

test("a classifier with softmax cross-entropy and the class metrics trains exactly like the interpreter", () => {
    const input = new gw.layers.Input({ "shape": [6] });
    const hidden = new gw.layers.Dense({ "units": 5, "activation": "relu" }).connect(input);
    const scores = new gw.layers.Dense({ "units": 4 }).connect(hidden);
    const flags = new gw.layers.Dense({ "units": 2 }).connect(hidden);
    const built = buildModel({
        "inputs": [input],
        "outputs": [scores, flags],
        "losses": [new gw.losses.SoftmaxCrossEntropy(), new gw.losses.BinaryCrossEntropy()],
        "metrics": [
            new gw.metrics.CategoricalAccuracy({ "output": 0 }),
            new gw.metrics.MeanAbsoluteError({ "output": 0 }),
            new gw.metrics.BinaryAccuracy({ "output": 1 })
        ],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    const random = new Random(9, "classes");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 20; step++) {
        const batch = step % 3 === 2 ? 3 : 8;
        const classes = Array.from({ "length": batch * 4 }, (_, index) => (index % 4 === Math.floor(index / 4) % 4 ? 1 : 0));
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 6 }, () => random.normal()), [batch, 6]),
            [built.targetNames[0]]: new Tensor(classes, [batch, 4]),
            [built.targetNames[1]]: new Tensor(Array.from({ "length": batch * 2 }, () => random.below(2)), [batch, 2]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    // The weights, Adam's moments and the metrics' accumulators.
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
});

test("class numbers as targets, with an ignored class, train exactly like the interpreter", () => {
    const steps = new gw.layers.Input({ "shape": [5, 6] });
    const scores = new gw.layers.Dense({ "units": 4 }).connect(new gw.layers.Dense({ "units": 8, "activation": "relu" }).connect(steps));
    const built = buildModel({
        "inputs": [steps],
        "outputs": [scores],
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy({ "ignoreClass": -1 })],
        "metrics": [new gw.metrics.SparseCategoricalAccuracy({ "ignoreClass": -1 })],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    assert.deepEqual(graph.inputs.get(built.targetNames[0]).shape, [BATCH, 5]);
    assert.equal(graph.inputs.get(built.targetNames[0]).dtype, "int32");
    const random = new Random(19, "class numbers");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 12; step++) {
        const batch = step % 3 === 2 ? 3 : 6;
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 30 }, () => random.normal()), [batch, 5, 6]),
            // Classes 0 to 3, padding (-1), and now and then a number that names no class (4).
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 5 }, () => random.below(6) - 1), [batch, 5], { "dtype": "int32" }),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
});

test("model.plan() shows units, layers, kernels and memory", async () => {
    const input = new gw.layers.Input({ "shape": [4], "name": "plan_input" });
    const hidden = new gw.layers.Dense({ "units": 8, "activation": "relu", "name": "plan_hidden" }).connect(input);
    const output = new gw.layers.Dense({ "units": 2, "name": "plan_output" }).connect(hidden);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam()
    });

    const plan = model.plan();
    assert.ok(plan.peakMemory > 0);
    // Each layer is one op (its product, bias and activation; see ops/rewrites.js), and the
    // backward pass has the products for the gradients with respect to the weights and to the
    // hidden layer, each with a transposed operand, which it reads as it is (matmulTransposed).
    const layers = plan.nodes.filter((node) => node.op === "dense");
    assert.deepEqual(layers.map((node) => node.layer), ["plan_hidden", "plan_output"]);
    assert.ok(layers.every((node) => node.kernel === cpuKernel("dense") && node.dtype === "float32"));
    const products = plan.nodes.filter((node) => node.op === "matmulTransposed");
    assert.equal(products.length, 3);
    assert.ok(products.every((node) => node.kernel === cpuKernel("matmulTransposed") && node.dtype === "float32" && node.computeDType === "float32"));
    assert.ok(!plan.nodes.some((node) => node.op === "transpose" || node.op === "matmul"));
    assert.ok(plan.nodes.some((node) => node.kernel.endsWith(".generated") && node.op.startsWith("fused(")));
    assert.ok(plan.nodes.some((node) => node.layer === "plan_hidden"));
    assert.ok(plan.nodes.some((node) => node.layer.includes("optimizer")));
    // The plan is a copy.
    plan.nodes.length = 0;
    assert.ok(model.plan().nodes.length > 0);

    // Memory grows with the batch size that was last trained.
    const small = model.plan().peakMemory;
    const dataset = new gw.data.Dataset(async () => ({ "x": new Tensor([1, 2, 3, 4], [4]), "y": new Tensor([1, 0], [2]) }), { "batch": 16 });
    dataset.add(...new Array(16).fill(0));
    await model.fit(dataset, { "epochs": 1 });
    assert.ok(model.plan().peakMemory > small);
    assert.throws(() => model.plan("elsewhere"), /does not run on resource "elsewhere"/);
    // The memory is always for the last training batch; there is no option to ask for another.
    assert.throws(() => model.plan({ "batch": 64 }), /plan\(\) takes the id of a resource \(a string\) or nothing, not an object\. The memory it shows is for the batch size of the last training step\./);

    const resource = gw.backend.listResources()[0].id;
    assert.ok(gw.memory().bytes[resource] > 0);
    await model.dispose();
    assert.equal(gw.memory().bytes[resource], undefined);
    assert.throws(() => model.plan(), /has been disposed/);
});

test("compile options force a kernel or turn fusion off, without changing results", async () => {
    const train = async (compile) => {
        const input = new gw.layers.Input({ "shape": [3], "name": "option_input" });
        const hidden = new gw.layers.Dense({ "units": 4, "activation": "relu", "name": "option_hidden" }).connect(input);
        const output = new gw.layers.Dense({ "units": 2, "name": "option_output" }).connect(hidden);
        const model = await gw.model.create({
            "inputs": [input],
            "outputs": [output],
            "losses": [new gw.losses.MeanSquaredError()],
            "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
            compile
        });
        const dataset = new gw.data.Dataset(async (n) => ({ "x": new Tensor([n, n * 2, 1], [3]), "y": new Tensor([n, -n], [2]) }), { "batch": 2 });
        dataset.add(0.1, 0.5, -0.3, 0.9);
        const history = await model.fit(dataset, { "epochs": 4 });
        const kernels = model.plan().nodes.map((node) => node.kernel);
        await model.dispose();
        return { "losses": history.map((logs) => logs.losses.train[0]), kernels };
    };
    const normal = await train(undefined);
    const reference = await train({ "kernels": { "matmul": "js.matmul.reference" } });
    const unfused = await train({ "fusion": false });

    assert.deepEqual(reference.losses, normal.losses);
    assert.deepEqual(unfused.losses, normal.losses);
    assert.ok(normal.kernels.includes(cpuKernel("matmulTransposed")) && normal.kernels.some((name) => name.endsWith(".generated")));
    assert.ok(reference.kernels.includes("js.matmul.reference") && !reference.kernels.includes("js.matmul.rows"));
    assert.ok(!unfused.kernels.some((name) => name.endsWith(".generated")) && unfused.kernels.includes("js.add.reference"));

    const input = new gw.layers.Input({ "shape": [1] });
    const base = { "inputs": [input], "outputs": [new gw.layers.Dense({ "units": 1 }).connect(input)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };
    // A wrong kernel name fails in model.create(), not at the first training step.
    await assert.rejects(gw.model.create({ ...base, "compile": { "kernels": { "matmul": "js.nope" } } }), new RegExp(`Kernel "js.nope" cannot run op "matmul" on backend "${CPU.name}". Kernels that can: (wasm.matmul.simd, )?js.matmul.reference, js.matmul.rows`));
});

test("a convolutional network trains exactly like the interpreter", () => {
    const input = new gw.layers.Input({ "shape": [6, 6, 2] });
    const first = new gw.layers.Conv2D({ "filters": 3, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
    const pooled = new gw.layers.MaxPooling2D().connect(first);
    const second = new gw.layers.Conv2D({ "filters": 4, "kernelSize": 2, "strides": 1 }).connect(pooled);
    const averaged = new gw.layers.AveragePooling2D().connect(second);
    const global = new gw.layers.GlobalMaxPooling2D().connect(averaged);
    const scores = new gw.layers.Dense({ "units": 3 }).connect(global);
    const built = buildModel({
        "inputs": [input],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "metrics": [new gw.metrics.CategoricalAccuracy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    const random = new Random(10, "images");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 12; step++) {
        const batch = step % 3 === 2 ? 3 : 5;
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 72 }, () => random.normal()), [batch, 6, 6, 2]),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 3 }, (_, index) => (index % 3 === step % 3 ? 1 : 0)), [batch, 3]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    // The fast kernels did the work.
    const kernels = new Set(executable.plan(5).nodes.map((node) => node.kernel));
    executable.dispose();
    for (const name of ["conv2dBias", "conv2dTranspose", "conv2dKernelGradient"].map(cpuKernel)) {
        assert.ok(kernels.has(name), name);
    }
});

test("a model with dropout, normalization, an embedding and a concatenation trains exactly like the interpreter", () => {
    const tokens = new gw.layers.Input({ "shape": [3], "dtype": "int32" });
    const numbers = new gw.layers.Input({ "shape": [4] });
    const embedded = new gw.layers.Flatten().connect(new gw.layers.Embedding({ "inputDim": 6, "outputDim": 2 }).connect(tokens));
    const joined = new gw.layers.Concatenate().connect(embedded, numbers);
    const hidden = new gw.layers.Dense({ "units": 8, "activation": "relu" }).connect(joined);
    const normal = new gw.layers.BatchNormalization().connect(hidden);
    const dropped = new gw.layers.Dropout({ "rate": 0.25 }).connect(normal);
    const scores = new gw.layers.Dense({ "units": 3 }).connect(new gw.layers.LayerNormalization().connect(dropped));
    const built = buildModel({
        "inputs": [tokens, numbers],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    const random = new Random(11, "embedded");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 12; step++) {
        const batch = step % 3 === 2 ? 3 : 5;
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 3 }, () => random.below(7)), [batch, 3], { "dtype": "int32" }),
            [built.inputNames[1]]: new Tensor(Array.from({ "length": batch * 4 }, () => random.normal()), [batch, 4]),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 3 }, (_, index) => (index % 3 === step % 3 ? 1 : 0)), [batch, 3]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" }),
            [RANDOM_STEP]: new Tensor([step], [], { "dtype": "uint32" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
    // The moving averages of the normalization moved.
    const movingMean = [...graph.variables.keys()].find((name) => name.endsWith("/movingMean"));
    assert.ok(compiled.get(movingMean).data.some((value) => value !== 0));
});

test("a model of Dense layers on sequences trains exactly like the interpreter", () => {
    const steps = new gw.layers.Input({ "shape": [4, 3] });
    const hidden = new gw.layers.Dense({ "units": 5, "activation": "relu" }).connect(steps);
    const scores = new gw.layers.Dense({ "units": 2 }).connect(hidden);
    const built = buildModel({
        "inputs": [steps],
        "outputs": [scores],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    assert.deepEqual(graph.inputs.get(built.targetNames[0]).shape, [BATCH, 4, 2]);
    const random = new Random(29, "sequences");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    // The training step runs both layers as dense ops, also in the backward pass's products.
    const kernels = executable.plan(3).nodes.map((node) => node.kernel);
    assert.equal(kernels.filter((kernel) => kernel === cpuKernel("dense")).length, 2);
    for (let step = 0; step < 8; step++) {
        const batch = step % 3 === 2 ? 2 : 3;
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": batch * 12 }, () => random.normal()), [batch, 4, 3]),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 8 }, () => random.normal()), [batch, 4, 2]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
});

// A Transformer block (embedding, positions, causal attention with dropout, a residual connection,
// layer normalization and Dense layers) trains bit for bit like the interpreter. With `mask`, its
// attention takes a PaddingMask of the tokens too, which are padded with 0 in front: steps that
// may look at no position (padding, and every step of a sequence of padding alone) included.
// Attention is one op, and its gradient another, also in training: attentionDropout and its
// gradient with dropout, attention and attentionGrad without.
function transformerBlockTrainsExactly(mask, dropout = 0.25) {
    const tokens = new gw.layers.Input({ "shape": [6], "dtype": "int32" });
    const embedded = new gw.layers.PositionEmbedding().connect(new gw.layers.Embedding({ "inputDim": 7, "outputDim": 8 }).connect(tokens));
    const sources = mask ? [embedded, new gw.layers.PaddingMask().connect(tokens)] : [embedded];
    const attended = new gw.layers.MultiHeadAttention({ "heads": 2, "keyDim": 4, "causal": true, mask, dropout, "seed": 3 }).connect(...sources);
    const block = new gw.layers.LayerNormalization().connect(new gw.layers.Add().connect(embedded, attended));
    const scores = new gw.layers.Dense({ "units": 5 }).connect(new gw.layers.Dense({ "units": 12, "activation": "relu" }).connect(block));
    const built = buildModel({
        "inputs": [tokens],
        "outputs": [scores],
        "losses": [new gw.losses.SoftmaxCrossEntropy()],
        "optimizer": new gw.optimizers.AdamW({ "learningRate": 0.01 })
    });
    const { graph, train } = built;
    const random = new Random(37, "transformer");
    // 0 to 6 tokens from 1 to 6, after padding.
    const padded = () => {
        const padding = 6 - random.below(7);
        return Array.from({ "length": 6 }, (_, step) => (step < padding ? 0 : 1 + random.below(6)));
    };
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    const attentionOps = executable.plan(4).nodes.filter((node) => node.op.startsWith("attention")).map((node) => node.kernel);
    assert.deepEqual(new Set(attentionOps), new Set((dropout > 0 ? ["attentionDropout", "attentionDropoutGrad"] : ["attention", "attentionGrad"]).map(cpuKernel)));
    for (let step = 0; step < 6; step++) {
        const batch = step % 3 === 2 ? 2 : 4;
        const sequences = mask ? Array.from({ "length": batch }, padded).flat() : Array.from({ "length": batch * 6 }, () => random.below(7));
        const feeds = {
            [built.inputNames[0]]: new Tensor(sequences, [batch, 6], { "dtype": "int32" }),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": batch * 30 }, (_, index) => (index % 5 === (step + Math.floor(index / 5)) % 5 ? 1 : 0)), [batch, 6, 5]),
            [LEARNING_RATE]: new Tensor([0.01], [], { "dtype": "float64" }),
            // Only dropout draws random numbers.
            ...(dropout > 0 ? { [RANDOM_STEP]: new Tensor([step], [], { "dtype": "uint32" }) } : {})
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        actual.forEach((tensor, index) => assert.deepEqual(tensor[VALUES], expected[index][VALUES], `fetch ${index} at step ${step}`));
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
}

test("a Transformer block with attention dropout trains exactly like the interpreter", () => {
    transformerBlockTrainsExactly(false);
});

test("a Transformer block with a padding mask and the causal mask trains exactly like the interpreter", () => {
    transformerBlockTrainsExactly(true);
});

test("a Transformer block without dropout trains exactly like the interpreter, also with a padding mask", () => {
    transformerBlockTrainsExactly(false, 0);
    transformerBlockTrainsExactly(true, 0);
});

// --- Diagnostics ------------------------------------------------------------------------------

test("diagnostics: a packed dtype is calculated in a wider one, and the model says so", async () => {
    // A layer whose weights and product are fp8.
    class Fp8Dense extends gw.layers.Layer {
        build([shape]) {
            this.weights = this.addVariable("weights", [shape.at(-1), 3], { "dtype": "fp8_e4m3", "initializer": new gw.initializers.HeNormal() });
        }

        call([x], ops) {
            return ops.cast(ops.matmul(ops.cast(x, "fp8_e4m3"), ops.read(this.weights)), "float32");
        }
    }
    const input = new gw.layers.Input({ "shape": [4] });
    const narrow = new Fp8Dense({ "name": "fp8_layer" }).connect(input);
    const options = { "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };
    const model = await gw.model.create({ "inputs": [input], "outputs": [narrow], ...options });
    const resource = gw.backend.listResources().find((info) => info.backend === CPU.name).id;
    const [widened, masters] = model.diagnostics();
    assert.deepEqual(widened, {
        "level": "warning",
        "code": "dtype-widened",
        "message": `fp8_e4m3 is not calculated natively on resource "${resource}": it is calculated in float32 and each result is rounded back to fp8_e4m3. The results are fp8_e4m3's; the speed is float32's.`,
        resource,
        "dtype": "fp8_e4m3",
        "computeDType": "float32",
        // The optimizer is not among them: it updates the float32 master.
        "ops": ["cast", "matmul", "transpose"],
        "layers": ["fp8_layer"]
    });
    assert.deepEqual({ ...masters, "message": undefined }, {
        "level": "info",
        "code": "master-weights",
        "message": undefined,
        resource,
        "dtype": "fp8_e4m3",
        "masterDType": "float32",
        "ops": [],
        "layers": ["fp8_layer"],
        "variables": ["fp8_layer/weights"]
    });
    assert.match(masters.message, /Variable fp8_layer\/weights of fp8_e4m3 is kept and trained in float32/);
    assert.equal(model.diagnostics().length, 2);
    assert.ok(model.plan().nodes.some((node) => node.op === "matmul" && node.dtype === "fp8_e4m3" && node.computeDType === "float32"));
    assert.throws(() => model.diagnostics("elsewhere"), /does not run on resource "elsewhere"/);
    assert.throws(() => model.diagnostics(0), /diagnostics\(\) takes the id of a resource \(a string\) or nothing, not a number\.$/);
    await model.dispose();
    assert.throws(() => model.diagnostics(), /has been disposed/);

    // Packed integers are calculated in doubles on the CPU, so that sums saturate instead of wrapping.
    const counter = new gw.layers.Input({ "shape": [4] });
    class Int4Sum extends gw.layers.Layer {
        call([x], ops) {
            return ops.cast(ops.reduceSum(ops.cast(x, "int4"), [1], true), "float32");
        }
    }
    const summed = await gw.model.create({ "inputs": [counter], "outputs": [new Int4Sum().connect(counter)], ...options });
    assert.deepEqual(summed.diagnostics().map(({ code, dtype, computeDType }) => [code, dtype, computeDType]), [["dtype-widened", "int4", "float64"]]);
    assert.match(summed.diagnostics()[0].message, /each result is saturated back to int4/);
    await summed.dispose();

    // A model in native dtypes runs as it says: nothing to tell.
    const plain = new gw.layers.Input({ "shape": [4] });
    const ordinary = await gw.model.create({ "inputs": [plain], "outputs": [new gw.layers.Dense({ "units": 2 }).connect(plain)], ...options, "metrics": [new gw.metrics.PSNR()] });
    assert.deepEqual(ordinary.diagnostics(), []);
    await ordinary.dispose();
});

// --- Master weights ---------------------------------------------------------------------------

// Starting values of 1.
class Ones extends gw.initializers.Initializer {
    initialize(shape) {
        return new Float32Array(shape.reduce((count, size) => count * size, 1)).fill(1);
    }
}

// y = x * factor, with the factor in fp8.
class Fp8Scale extends gw.layers.Layer {
    build([shape]) {
        this.factor = this.addVariable("factor", [shape.at(-1)], { "dtype": "fp8_e4m3", "initializer": new Ones() });
    }

    call([x], ops) {
        return ops.mul(x, ops.cast(ops.read(this.factor), "float32"));
    }
}

test("master weights: a narrow weight trains in float32, and every forward pass uses it rounded", async () => {
    const input = new gw.layers.Input({ "shape": [1] });
    const scale = new Fp8Scale({ "name": "scale" }).connect(input);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [scale],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    assert.equal(scale.factor.dtype, "fp8_e4m3");
    assert.equal(scale.factor.masterDType, "float32");

    // The factor starts at 1 and should become 1.2. Adam moves it by about 0.01 per step,
    // far less than the gap to the next fp8 value (1.125): rounded into fp8 after every step,
    // the factor would never move.
    const dataset = new Dataset(async () => ({ "x": new Tensor([1], [1]), "y": new Tensor([1.2], [1]) }), { "batch": 1 });
    dataset.add(0);
    using one = new Tensor([1], [1, 1]);
    const prediction = async (options) => {
        const output = await model.predict(one, options);
        const [value] = await output.data();
        output.dispose();
        return value;
    };
    assert.equal(await prediction(), 1);
    await model.fit(dataset, { "epochs": 15 });
    const master = await prediction({ "weights": "master" });
    const declared = await prediction();
    assert.ok(master > 1.1 && master < 1.2, `master ${master}`);
    // The model calculates with the master rounded to fp8.
    using rounded = new Tensor([master], [1], { "dtype": "fp8_e4m3" });
    assert.equal(declared, (await rounded.data())[0]);
    assert.notEqual(declared, 1);

    // evaluate() measures either; the difference is what fp8 costs.
    const used = await model.evaluate(dataset);
    const masters = await model.evaluate(dataset, { "weights": "master" });
    assertClose(used.losses, [(1.2 - declared) ** 2]);
    assertClose(masters.losses, [(1.2 - master) ** 2]);

    await assert.rejects(model.evaluate(dataset, { "weights": "fp8" }), /"weights" must be "declared", "master" or "average"/);
    await assert.rejects(model.predict(one, "master"), /The options of predict\(\) must be an object/);
    await model.dispose();
});

test("master weights: only for trained narrow floats; the compiled step trains exactly like the interpreter", async () => {
    class Variables extends gw.layers.Layer {
        build([shape]) {
            const size = shape.at(-1);
            this.half = this.addVariable("half", [size], { "dtype": "float16", "initializer": new Ones() });
            this.wide = this.addVariable("wide", [size], { "dtype": "float64", "initializer": new Ones() });
            this.plain = this.addVariable("plain", [size], { "initializer": new Ones() });
            this.frozen = this.addVariable("frozen", [size], { "dtype": "fp8_e5m2", "trainable": false, "initializer": new Ones() });
            this.ternary = this.addVariable("ternary", [size], { "dtype": new gw.dtypes.Codebook({ "levels": [-1, 0, 1] }), "initializer": new Ones() });
        }

        call([x], ops) {
            const factors = [this.half, this.wide, this.plain, this.frozen, this.ternary].map((variable) => ops.cast(ops.read(variable), "float32"));
            return factors.reduce((product, factor) => ops.mul(product, factor), x);
        }
    }
    const input = new gw.layers.Input({ "shape": [4] });
    const layer = new Variables({ "name": "variables" }).connect(input);
    const built = buildModel({ "inputs": [input], "outputs": [layer], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.05 }) });
    const { graph, train } = built;
    // float16 and the codebook get float32 masters; float32 and float64 are wide enough, and a
    // frozen variable is never updated.
    assert.deepEqual([layer.half, layer.wide, layer.plain, layer.frozen, layer.ternary].map(({ dtype, masterDType, trainable }) => [dtype, masterDType, trainable]), [
        ["float16", "float32", true],
        ["float64", "float64", true],
        ["float32", "float32", true],
        ["fp8_e5m2", "fp8_e5m2", false],
        [layer.ternary.dtype, "float32", true]
    ]);
    assert.deepEqual(built.masterVariables.map((variable) => variable.name), ["variables/half", "variables/ternary"]);

    // A saved graph keeps its master weights.
    const restored = deserializeGraph(serializeGraph(graph));
    assert.equal(restored.getVariable("variables/half").masterDType, "float32");
    assert.equal(restored.getVariable("variables/frozen").masterDType, "fp8_e5m2");

    // Bit for bit as the interpreter, and the masters move by less than a step of their dtype.
    const random = new Random(9, "masters");
    const reference = new VariableStore(graph);
    const compiled = new VariableStore(graph);
    const executable = new Executable(graph, train, options());
    for (let step = 0; step < 10; step++) {
        const feeds = {
            [built.inputNames[0]]: new Tensor(Array.from({ "length": 12 }, () => random.normal()), [3, 4]),
            [built.targetNames[0]]: new Tensor(Array.from({ "length": 12 }, () => random.normal()), [3, 4]),
            [LEARNING_RATE]: new Tensor([0.05], [], { "dtype": "float64" })
        };
        const expected = run(graph, { feeds, "fetches": train.fetches, "variables": reference, "assign": train.assigns });
        const actual = executable.run({ feeds, "variables": compiled });
        assert.deepEqual(actual[0][VALUES], expected[0][VALUES], `loss at step ${step}`);
        [...expected, ...actual, ...Object.values(feeds)].forEach((tensor) => tensor.dispose());
    }
    for (const name of graph.variables.keys()) {
        assert.deepEqual(compiled.get(name).data, reference.get(name).data, name);
    }
    executable.dispose();
    // The masters are float32 and have left the values their dtypes can hold.
    const half = compiled.get("variables/half").data;
    assert.ok(half instanceof Float32Array);
    assert.ok(Array.from(half).some((value) => Math.f16round(value) !== value), Array.from(half).join(", "));
    assert.deepEqual(Array.from(compiled.get("variables/frozen").data), [1, 1, 1, 1]);
});

// --- Compile errors ---------------------------------------------------------------------------

test("a CompileError lists every problem of every step", async () => {
    const input = new gw.layers.Input({ "shape": [2] });
    const output = new gw.layers.Dense({ "units": 1 }).connect(input);
    const options = { "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() };
    const failure = await gw.model.create({ ...options, "compile": { "kernels": { "matmul": "nope", "reshape": "js.reshape.reference", "add": "js.matmul.rows" } } })
        .then(() => null, (error) => error);
    assert.ok(failure instanceof gw.errors.CompileError && failure instanceof gw.errors.GradWeaverError);
    assert.equal(failure.name, "CompileError");
    // Each problem once, although the training, evaluation and prediction steps all have it.
    assert.deepEqual(failure.diagnostics.map(({ level, code, ops }) => [level, code, ops]), [
        ["error", "kernel-not-found", ["matmul"]],
        ["error", "kernel-not-applicable", ["reshape"]],
        ["error", "kernel-not-found", ["add"]]
    ]);
    assert.ok(failure.diagnostics.every((diagnostic) => diagnostic.resource === failure.diagnostics[0].resource && typeof diagnostic.resource === "string"));
    assert.equal(failure.message, failure.diagnostics.map((diagnostic) => diagnostic.message).join("\n"));
    // The layers are free for another attempt.
    const model = await gw.model.create(options);
    await model.dispose();
});
