// The extension API, through the public package: ops of the user's own (gw.ops.define), composite
// and primitive; kernels of plugins (gw.backend.registerKernel) for "js", which "wasm" runs too,
// and "webgpu" (where there is an adapter), tied to the backend interface version; rewrite rules
// (gw.compiler.registerRewrite); and models that use such ops: trained, saved, loaded, exported.
// Ops, kernels and rules are global, so each test defines its own names, and the rewrite rule
// matches only the layer that is written for it.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";
import { deserializeGraph, serializeGraph } from "../src/core/graph/serialize.js";
import { CPU, newGraph } from "./helpers.js";
import { exportBytes, waveSamples } from "./models.js";

const { Layer, Input, Dense } = gw.layers;
const { HeNormal } = gw.initializers;

// softsign(x) = x / (1 + |x|), composite; leaky(x, slope), composite with an attribute; square(x),
// primitive, with a reference kernel and a gradient rule; cube(x), primitive without one.
gw.ops.define({
    "name": "softsign",
    "inputs": ["x"],
    "shape": ([x]) => x,
    "dtype": ([x]) => x,
    "decompose": (ops, [x]) => ops.div(x, ops.add(ops.abs(x), 1))
});
gw.ops.define({
    "name": "leaky",
    "inputs": ["x"],
    "attrs": { "slope": { "type": "number", "default": 0.1 } },
    "args": ["slope"],
    "shape": ([x]) => x,
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { slope }) => ops.maximum(x, ops.mul(x, slope))
});
gw.ops.define({
    "name": "square",
    "inputs": ["x"],
    "shape": ([x]) => x,
    "dtype": ([x]) => x,
    "reference": ([x], attrs, output) => {
        const values = output.data ?? new Float64Array(x.data.length);
        for (let i = 0; i < x.data.length; i++) {
            values[i] = x.data[i] * x.data[i];
        }
        return values;
    },
    "grad": (ops, [x], outputs, [g]) => [ops.mul(ops.mul(g, x), 2)]
});
gw.ops.define({
    "name": "cube",
    "inputs": ["x"],
    "shape": ([x]) => x,
    "dtype": ([x]) => x,
    "reference": ([x], attrs, output) => {
        const values = output.data ?? new Float64Array(x.data.length);
        x.data.forEach((value, i) => {
            values[i] = value * value * value;
        });
        return values;
    }
});

// A layer that applies `apply(x, ops)`: an op of the user's own, or the same with built-in ops.
class Apply extends Layer {
    constructor(options) {
        super(options);
        this.apply = options.apply;
    }

    call([x], ops) {
        return this.apply(x, ops);
    }
}

const samples = waveSamples(48);

// Trains a small model whose hidden layer is followed by `apply`, on `backend`; returns the
// losses of each epoch, the model's predictions for the first samples, and the model (open).
async function train(backend, apply, { epochs = 2, keep = false, name } = {}) {
    const resource = await gw.backend.addResource({ backend });
    const input = new Input({ "shape": [8] });
    const hidden = new Dense({ "units": 16, "kernelInitializer": new HeNormal({ "seed": 1 }) }).connect(input);
    const applied = new Apply({ apply, name }).connect(hidden);
    const output = new Dense({ "units": 2, "kernelInitializer": new HeNormal({ "seed": 2 }) }).connect(applied);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "resources": [resource],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const dataset = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [8]), "y": new gw.data.Tensor(y, [2]) }), { "batch": 16 });
    dataset.add(...samples);
    const logs = await model.fit(dataset, { epochs });
    using probe = new gw.data.Tensor(samples.slice(0, 4).flatMap((sample) => sample.x), [4, 8]);
    const predicted = await model.predict(probe);
    const predictions = await predicted.data();
    predicted.dispose();
    const result = { "losses": logs.map((log) => log.losses.train[0]), predictions, model, resource };
    if (!keep) {
        model.dispose();
        await gw.backend.removeResource(resource);
    }
    return result;
}

test("a composite op of one's own is a method of the op builder, and trains as its decomposition does", async () => {
    const own = await train(CPU.name, (x, ops) => ops.leaky(ops.softsign(x), 0.3));
    const builtIn = await train(CPU.name, (x, ops) => {
        const softsign = ops.div(x, ops.add(ops.abs(x), 1));
        return ops.maximum(softsign, ops.mul(softsign, 0.3));
    });
    assert.deepEqual(own.losses, builtIn.losses);
    assert.deepEqual(own.predictions, builtIn.predictions);
    // The attribute's default.
    const defaulted = await train(CPU.name, (x, ops) => ops.leaky(x));
    const explicit = await train(CPU.name, (x, ops) => ops.leaky(x, 0.1));
    assert.deepEqual(defaulted.losses, explicit.losses);
});

test("a primitive op of one's own runs its reference kernel on \"js\" and \"wasm\", with its gradient rule", async () => {
    const builtIn = await train("js", (x, ops) => ops.mul(x, x));
    for (const backend of ["js", "wasm"]) {
        const own = await train(backend, (x, ops) => ops.square(x));
        assert.deepEqual(own.losses, builtIn.losses, backend);
        assert.deepEqual(own.predictions, builtIn.predictions, backend);
    }
    // Without a gradient rule, nothing can be trained through it.
    await assert.rejects(train(CPU.name, (x, ops) => ops.cube(x)), /Op "cube" has no gradient/);
});

test("ops.define() checks what it is given", () => {
    const op = (fields) => ({ "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x, "decompose": (ops, [x]) => x, ...fields });
    assert.throws(() => gw.ops.define(op({ "name": "2fast" })), /must be an identifier/);
    assert.throws(() => gw.ops.define(op({ "name": "constructor" })), /the op builder has a method of that name/);
    assert.throws(() => gw.ops.define(op({ "name": "input" })), /the op builder has a method of that name/);
    assert.throws(() => gw.ops.define(op({ "name": "add" })), /There is already an op named "add"/);
    assert.throws(() => gw.ops.define(op({ "name": "softsign" })), /There is already an op named "softsign"/);
    assert.throws(() => gw.ops.define(op({ "name": "both", "reference": () => null })), /and not both/);
    assert.throws(() => gw.ops.define(op({ "name": "neither", "decompose": undefined })), /needs "decompose"/);
    assert.throws(() => gw.ops.define(op({ "name": "flagged", "elementwise": true })), /unknown field "elementwise"/);
    assert.throws(() => gw.ops.define(op({ "name": "badGrad", "grad": 3 })), /"grad" must be a function/);
    assert.throws(() => gw.ops.define(op({ "name": "badAttr", "attrs": { "k": { "type": "complex" } } })), /unknown type "complex"/);
    assert.throws(() => gw.ops.define(op({ "name": "noShape", "shape": undefined })), /"shape" and "dtype" rules are required/);
});

test("a kernel of a plugin for \"js\" is chosen by cost, also on \"wasm\", and gives its results", async () => {
    let calls = 0;
    gw.backend.registerKernel({
        "op": "square",
        "backend": "js",
        "name": "plugin.square.loop",
        "interfaceVersion": gw.backend.interfaceVersion,
        "dtypes": ["float32"],
        "cost": () => 0.01,
        "create": () => ({
            "run": ([x], output) => {
                calls++;
                for (let i = 0; i < x.data.length; i++) {
                    output.data[i] = x.data[i] * x.data[i];
                }
                return output.data;
            }
        })
    });
    const builtIn = await train("js", (x, ops) => ops.mul(x, x));
    for (const backend of ["js", "wasm"]) {
        const before = calls;
        const own = await train(backend, (x, ops) => ops.square(x), { "keep": true });
        assert.ok(calls > before, `${backend}: the plugin's kernel ran`);
        assert.ok(own.model.plan().nodes.some((node) => node.kernel === "plugin.square.loop"), backend);
        assert.deepEqual(own.losses, builtIn.losses, backend);
        own.model.dispose();
        await gw.backend.removeResource(own.resource);
    }
});

test("a composite op whose only kernel has limits is its decomposition, and its kernel runs next to a general one", async () => {
    gw.ops.define({
        "name": "halve",
        "inputs": ["x"],
        "shape": ([x]) => x,
        "dtype": ([x]) => x,
        "decompose": (ops, [x]) => ops.mul(x, 0.5)
    });
    const halving = (name, supports) => ({
        "op": "halve", "backend": "js", name, "interfaceVersion": 1, "dtypes": ["float32"], "cost": () => (supports ? 0.01 : 0.5), supports,
        "create": () => ({ "run": ([x], output) => output.data.map((_, i) => x.data[i] * 0.5) })
    });
    // Only a kernel with limits: the op is lowered, rather than a step that fails to compile.
    gw.backend.registerKernel(halving("plugin.halve.limited", (node) => node.output.shape.at(-1) === 16));
    const builtIn = await train(CPU.name, (x, ops) => ops.mul(x, 0.5));
    const lowered = await train(CPU.name, (x, ops) => ops.halve(x), { "keep": true });
    assert.ok(!lowered.model.plan().nodes.some((node) => node.op === "halve"));
    assert.deepEqual(lowered.losses, builtIn.losses);
    lowered.model.dispose();
    await gw.backend.removeResource(lowered.resource);
    // With a general kernel next to it, the op is kept, and the one with limits runs where it applies.
    gw.backend.registerKernel(halving("plugin.halve.general", undefined));
    const kept = await train(CPU.name, (x, ops) => ops.halve(x), { "keep": true });
    assert.ok(kept.model.plan().nodes.some((node) => node.op === "halve" && node.kernel === "plugin.halve.limited"));
    assert.deepEqual(kept.losses, builtIn.losses);
    kept.model.dispose();
    await gw.backend.removeResource(kept.resource);
});

test("registerKernel() refuses a kernel written for another backend interface, or that is malformed", () => {
    const kernel = (fields) => ({ "op": "square", "backend": "js", "name": "plugin.square.other", "interfaceVersion": 1, "create": () => ({ "run": () => null }), ...fields });
    assert.equal(gw.backend.interfaceVersion, 1);
    assert.throws(() => gw.backend.registerKernel(kernel({ "interfaceVersion": 2 })), /was written for version 2 of the backend interface, but this version of GradWeaver implements version 1/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "interfaceVersion": undefined })), /declares no version of the backend interface/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "backend": "cuda" })), /there is no backend "cuda" that runs kernels/);
    // The other instance compiles a remote resource's steps with kernels of its own.
    assert.throws(() => gw.backend.registerKernel(kernel({ "backend": "remote" })), /no backend "remote" that runs kernels in this version of GradWeaver; there are "webgpu", "webgl2", "webgl", "wasm", "js"/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "op": "nothing" })), /Unknown op "nothing"/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "requiresGpu": true })), /unknown field "requiresGpu"/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "dtypes": "float32" })), /"dtypes" must be an array of dtype names/);
    // A name is taken once. (This kernel costs too much to be chosen over the others.)
    gw.backend.registerKernel(kernel({ "name": "plugin.square.twice", "cost": () => 1000 }));
    assert.throws(() => gw.backend.registerKernel(kernel({ "name": "plugin.square.twice", "cost": () => 1000 })), /already registered/);
});

test("a kernel of a plugin for \"webgpu\" runs an op of one's own on the GPU", async (context) => {
    if (!(await gw.backend.isAvailable("webgpu"))) {
        context.skip("no WebGPU adapter");
        return;
    }
    gw.backend.registerKernel({
        "op": "square",
        "backend": "webgpu",
        "name": "plugin.square.wgsl",
        "interfaceVersion": gw.backend.interfaceVersion,
        "dtypes": ["float32"],
        "create": (node, device) => {
            const count = node.output.shape.reduce((a, b) => a * b, 1);
            const pipeline = device.pipeline(`
                @group(0) @binding(0) var<storage, read> x: array<f32>;
                @group(0) @binding(1) var<storage, read_write> y: array<f32>;
                @compute @workgroup_size(64)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    if (id.x < ${count}u) {
                        y[id.x] = x[id.x] * x[id.x];
                    }
                }`);
            return {
                "run": ([x], output) => {
                    device.dispatch(pipeline, device.bindGroup(pipeline, [x.data, output.data]), [Math.ceil(count / 64), 1, 1]);
                }
            };
        }
    });
    const gpu = await train("webgpu", (x, ops) => ops.square(x), { "keep": true });
    assert.ok(gpu.model.plan().nodes.some((node) => node.kernel === "plugin.square.wgsl"));
    const cpu = await train("js", (x, ops) => ops.square(x));
    gpu.losses.forEach((loss, epoch) => assert.ok(Math.abs(loss - cpu.losses[epoch]) < 1e-4, `epoch ${epoch}: ${loss} against ${cpu.losses[epoch]}`));
    gpu.model.dispose();
    await gw.backend.removeResource(gpu.resource);
});

test("a model with ops of one's own saves, loads and exports to PyTorch", async () => {
    const trained = await train(CPU.name, (x, ops) => ops.square(ops.softsign(x)), { "keep": true });
    const loaded = await gw.model.load(await exportBytes(trained.model), { "resources": [trained.resource] });
    using probe = new gw.data.Tensor(samples.slice(0, 4).flatMap((sample) => sample.x), [4, 8]);
    const predicted = await loaded.predict(probe);
    assert.deepEqual(await predicted.data(), trained.predictions);
    predicted.dispose();
    loaded.dispose();
    // A composite op is written as its decomposition; a primitive one has no PyTorch counterpart.
    await assert.rejects(trained.model.export(() => {}, { "format": "pytorch" }), /op "square" has no PyTorch counterpart yet, and no decomposition/);
    trained.model.dispose();
    const composite = await train(CPU.name, (x, ops) => ops.softsign(x), { "keep": true });
    const files = {};
    await composite.model.export((chunk, file) => {
        files[file] = Buffer.concat([files[file] ?? Buffer.alloc(0), chunk]);
    }, { "format": "pytorch" });
    assert.match(files["model.py"].toString(), /torch\.abs/);
    composite.model.dispose();
    await gw.backend.removeResource(composite.resource);
    await gw.backend.removeResource(trained.resource);
});

test("a saved graph with an op this process does not know says to define it", () => {
    const { graph, ops } = newGraph();
    ops.softsign(ops.input("x", [2]));
    const data = serializeGraph(graph);
    data.nodes = data.nodes.map((node) => (node.op === "softsign" ? { ...node, "op": "notDefinedHere" } : node));
    assert.throws(() => deserializeGraph(data), /Unknown op "notDefinedHere" \(node \d+\): this process does not know it\. An op of your own or of a plugin is defined with gw\.ops\.define\(\)/);
});

// Last in this file: the rule applies to every model compiled afterwards in this process.
test("a rewrite rule puts a composite op of one's own in place of its pattern where a kernel runs it", async () => {
    // squareAdd(x, y) = x * x + y, with a "js" kernel that does that arithmetic.
    gw.ops.define({
        "name": "squareAdd",
        "inputs": ["x", "y"],
        "shape": ([x]) => x,
        "dtype": ([x]) => x,
        "decompose": (ops, [x, y]) => ops.add(ops.mul(x, x), y)
    });
    let calls = 0;
    gw.backend.registerKernel({
        "op": "squareAdd",
        "backend": "js",
        "name": "plugin.squareAdd.loop",
        "interfaceVersion": 1,
        "dtypes": ["float32"],
        "create": () => ({
            "run": ([x, y], output) => {
                calls++;
                for (let i = 0; i < output.data.length; i++) {
                    output.data[i] = Math.fround(Math.fround(x.data[i] * x.data[i]) + y.data[i]);
                }
                return output.data;
            }
        })
    });
    assert.throws(() => gw.compiler.registerRewrite({ "name": "to-square", "replacement": "square", "match": () => null }), /must be a composite op/);
    assert.throws(() => gw.compiler.registerRewrite({ "name": "odd", "replacement": "squareAdd", "match": () => null, "when": "always" }), /unknown field "when"/);
    // add(mul(x, x), x), in the layer named "squared" only.
    gw.compiler.registerRewrite({
        "name": "square-add",
        "replacement": "squareAdd",
        "match": (instruction, view) => {
            if (instruction.op !== "add" || !instruction.scopes.includes("squared")) {
                return null;
            }
            const product = view.producer(instruction.inputs[0]);
            if (product?.op !== "mul" || product.inputs[0] !== product.inputs[1] || view.uses(product.output) !== 1) {
                return null;
            }
            return { "nodes": [product, instruction], "inputs": [product.inputs[0], instruction.inputs[1]], "attrs": {} };
        }
    });
    const pattern = (x, ops) => ops.add(ops.mul(x, x), x);
    const rewritten = await train(CPU.name, pattern, { "name": "squared", "keep": true });
    assert.ok(calls > 0, "the replacement's kernel ran");
    assert.ok(rewritten.model.plan().nodes.some((node) => node.op === "squareAdd" && node.kernel === "plugin.squareAdd.loop"));
    // The same ops in another layer stay as they are, and train alike.
    const plain = await train(CPU.name, pattern, { "name": "plain", "keep": true });
    assert.ok(!plain.model.plan().nodes.some((node) => node.op === "squareAdd"));
    assert.deepEqual(rewritten.losses, plain.losses);
    for (const { model, resource } of [rewritten, plain]) {
        model.dispose();
        await gw.backend.removeResource(resource);
    }
});
