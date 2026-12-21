// The extension API, through the public package: ops of the user's own (gw.ops.define), composite
// and primitive; kernels of plugins (gw.backend.registerKernel) for "js", which "wasm" runs too,
// and "webgpu" (where there is an adapter), tied to the backend interface version; rewrite rules
// (gw.compiler.registerRewrite); and models that use such ops: trained, saved, loaded, exported.
// Ops, kernels and rules are global, so each test defines its own names, and the rewrite rule
// matches only the layer that is written for it.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { CPU } from "../../helpers/helpers.js";
import { exportBytes, waveSamples } from "../../helpers/models.js";

const { Layer, Input, Dense } = gw.layers;
const { HeNormal } = gw.initializers;

// isru(x) = x / sqrt(1 + x^2) (the inverse square root unit), composite; leaky(x, slope), composite
// with an attribute; sqr(x) = x^2, primitive, with a reference kernel and a gradient rule; cube(x),
// primitive without one.
gw.ops.define({
    "name": "isru",
    "inputs": ["x"],
    "shape": ([x]) => x,
    "dtype": ([x]) => x,
    "decompose": (ops, [x]) => ops.div(x, ops.sqrt(ops.add(ops.mul(x, x), 1)))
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
    "name": "sqr",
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

// Trains a small model whose hidden layer is followed by `apply`, on `backend` (with `compile`
// options); returns the losses of each epoch, the model's predictions for the first samples, and
// the model (open).
async function train(backend, apply, { epochs = 2, keep = false, name, compile } = {}) {
    const resource = await gw.backend.addResource({ backend });
    const input = new Input({ "shape": [8] });
    const hidden = new Dense({ "units": 16, "kernelInitializer": new HeNormal({ "seed": 1 }) }).connect(input);
    const applied = new Apply({ apply, name }).connect(hidden);
    const output = new Dense({ "units": 2, "kernelInitializer": new HeNormal({ "seed": 2 }) }).connect(applied);
    const model = await gw.model.create({
        "inputs": [input], "outputs": [output], "resources": [resource], compile,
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
    const own = await train(CPU.name, (x, ops) => ops.leaky(ops.isru(x), 0.3));
    const builtIn = await train(CPU.name, (x, ops) => {
        const isru = ops.div(x, ops.sqrt(ops.add(ops.mul(x, x), 1)));
        return ops.maximum(isru, ops.mul(isru, 0.3));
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
        const own = await train(backend, (x, ops) => ops.sqr(x));
        assert.deepEqual(own.losses, builtIn.losses, backend);
        assert.deepEqual(own.predictions, builtIn.predictions, backend);
    }
    // Without a gradient rule, nothing can be trained through it.
    await assert.rejects(train(CPU.name, (x, ops) => ops.cube(x)), /Op "cube" has no gradient/);
});

// Ops of several outputs: a composite one, and a primitive one with a gradient rule, whose kernel
// gives every output.
gw.ops.define({
    "name": "signParts", "inputs": ["x"], "outputs": ["positive", "negative"],
    "shape": ([x]) => [x, x], "dtype": ([x]) => [x, x],
    "decompose": (ops, [x]) => [ops.relu(x), ops.neg(ops.relu(ops.neg(x)))]
});
gw.ops.define({
    "name": "twiceAndNext", "inputs": ["x"], "outputs": ["twice", "next"],
    "shape": ([x]) => [x, x], "dtype": ([x]) => [x, x],
    "reference": ([x], attrs, [twice, next]) => [
        (twice.data ?? new Float32Array(x.data.length)).map((_, index) => x.data[index] * 2),
        (next.data ?? new Float32Array(x.data.length)).map((_, index) => x.data[index] + 1)
    ],
    // Each output's gradient, where one reaches it.
    "grad": (ops, inputs, outputs, [toTwice, toNext]) => {
        const parts = [toTwice === null ? null : ops.mul(toTwice, 2), toNext];
        const [first, second] = parts;
        return [first === null ? second : second === null ? first : ops.add(first, second)];
    }
});

test("an op of one's own with several outputs gives them all, and trains as the ops it stands for", async () => {
    const parts = await train(CPU.name, (x, ops) => {
        const [positive, negative] = ops.signParts(x);
        return ops.add(ops.mul(positive, 2), ops.mul(negative, 0.5));
    });
    const builtIn = await train(CPU.name, (x, ops) => ops.add(ops.mul(ops.relu(x), 2), ops.mul(ops.neg(ops.relu(ops.neg(x))), 0.5)));
    assert.deepEqual(parts.losses, builtIn.losses);
    assert.deepEqual(parts.predictions, builtIn.predictions);
    for (const backend of ["js", "wasm"]) {
        const own = await train(backend, (x, ops) => {
            const [twice, next] = ops.twiceAndNext(x);
            return ops.mul(twice, next);
        });
        const plain = await train(backend, (x, ops) => ops.mul(ops.mul(x, 2), ops.add(x, 1)));
        assert.deepEqual(own.losses, plain.losses, backend);
        assert.deepEqual(own.predictions, plain.predictions, backend);
    }
    // Only one output used: the other's gradient is null in the rule.
    const one = await train(CPU.name, (x, ops) => ops.twiceAndNext(x)[1]);
    const plainOne = await train(CPU.name, (x, ops) => ops.add(x, 1));
    assert.deepEqual(one.losses, plainOne.losses);
    gw.ops.define({ "name": "badKernel", "inputs": ["x"], "outputs": ["a", "b"], "shape": ([x]) => [x, x], "dtype": ([x]) => [x, x], "reference": ([x]) => x.data, "grad": (ops, inputs, outputs, gradients) => [gradients.find((gradient) => gradient !== null)] });
    await assert.rejects(train(CPU.name, (x, ops) => ops.badKernel(x)[0]), /must return an array of 2 results, one per output/);
    assert.throws(() => gw.ops.define({ "name": "signParts", "inputs": ["x"], "outputs": ["a", "b"], "shape": ([x]) => [x, x], "dtype": ([x]) => [x, x], "decompose": (ops, [x]) => [x, x] }), /There is already an op named "signParts"/);
});

test("ops.define() checks what it is given", () => {
    const op = (fields) => ({ "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x, "decompose": (ops, [x]) => x, ...fields });
    assert.throws(() => gw.ops.define(op({ "name": "2fast" })), /must be an identifier/);
    assert.throws(() => gw.ops.define(op({ "name": "constructor" })), /the op builder has a method of that name/);
    assert.throws(() => gw.ops.define(op({ "name": "input" })), /the op builder has a method of that name/);
    // The builder's split() is no op: an op of that name would be hidden by it.
    assert.throws(() => gw.ops.define(op({ "name": "split" })), /the op builder has a method of that name/);
    assert.throws(() => gw.ops.define(op({ "name": "add" })), /There is already an op named "add"/);
    assert.throws(() => gw.ops.define(op({ "name": "isru" })), /There is already an op named "isru"/);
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
        "op": "sqr",
        "backend": "js",
        "name": "plugin.sqr.loop",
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
        const own = await train(backend, (x, ops) => ops.sqr(x), { "keep": true });
        assert.ok(calls > before, `${backend}: the plugin's kernel ran`);
        assert.ok(own.model.plan().nodes.some((node) => node.kernel === "plugin.sqr.loop"), backend);
        assert.deepEqual(own.losses, builtIn.losses, backend);
        own.model.dispose();
        await gw.backend.removeResource(own.resource);
    }
});

test("a kernel of a plugin declares what it stores, calculates and sums in; one of float32 runs packed floats, cast around", async () => {
    // tripled(x) = 3x, primitive.
    gw.ops.define({
        "name": "tripled",
        "inputs": ["x"],
        "shape": ([x]) => x,
        "dtype": ([x]) => x,
        "reference": ([x], attrs, output) => {
            const values = output.data ?? new Float64Array(x.data.length);
            x.data.forEach((value, i) => {
                values[i] = value * 3;
            });
            return values;
        },
        "grad": (ops, inputs, outputs, [g]) => [ops.mul(g, 3)]
    });
    // The dtypes each kernel is made for: [input, output].
    const made = [];
    const tripling = (name, dtypes, cost) => ({
        "op": "tripled", "backend": "js", name, "interfaceVersion": gw.backend.interfaceVersion, dtypes, "cost": () => cost,
        "create": (node) => {
            made.push([name, node.inputs[0].dtype, node.output.dtype]);
            return { "run": ([x], output) => output.data.map((_, i) => x.data[i] * 3) };
        }
    });
    gw.backend.registerKernel(tripling("plugin.tripled.loop", [{ "storage": "float32", "accumulate": "float64" }], 0.01));
    // A family of dtypes: the FP8 formats, read as they are and calculated in float32.
    gw.backend.registerKernel(tripling("plugin.tripled.fp8", (dtype) => (dtype.startsWith("fp8") ? { "storage": dtype, "compute": "float32" } : null), 0.005));
    const lineOf = (model, dtype) => {
        const line = model.plan().nodes.find((node) => node.op === "tripled" && node.dtype === dtype);
        return [line.kernel, line.computeDType, line.accumulateDType];
    };
    for (const backend of ["js", "wasm"]) {
        const through = (dtype) => (x, ops) => ops.cast(ops.tripled(ops.cast(x, dtype)), "float32");
        const plain = await train(backend, (x, ops) => ops.tripled(x), { "keep": true });
        assert.deepEqual(lineOf(plain.model, "float32"), ["plugin.tripled.loop", "float32", "float64"], backend);
        // bfloat16, which the host holds in float32: the float32 kernel, made for float32, its
        // result rounded to bfloat16 afterwards, as the reference rounds it.
        made.length = 0;
        const narrow = await train(backend, through("bfloat16"), { "keep": true });
        assert.deepEqual(lineOf(narrow.model, "bfloat16"), ["plugin.tripled.loop", "float32", "float64"], backend);
        assert.ok(made.length > 0 && made.every((dtypes) => dtypes.join() === "plugin.tripled.loop,float32,float32"), backend);
        const reference = await train(backend, through("bfloat16"), { "compile": { "kernels": { "tripled": "js.tripled.reference" } } });
        assert.deepEqual(narrow.losses, reference.losses, backend);
        // An FP8 format, which the family takes as it is.
        const fp8 = await train(backend, through("fp8_e4m3"), { "keep": true });
        assert.deepEqual(lineOf(fp8.model, "fp8_e4m3"), ["plugin.tripled.fp8", "float32", "float32"], backend);
        // float64 and float16 are not declared: the reference kernel, which takes every dtype.
        const others = await train(backend, (x, ops) => ops.add(through("float64")(x, ops), through("float16")(x, ops)), { "keep": true });
        assert.deepEqual(lineOf(others.model, "float64"), ["js.tripled.reference", "float64", "float64"], backend);
        assert.deepEqual(lineOf(others.model, "float16"), ["js.tripled.reference", "float16", "float64"], backend);
        for (const { model, resource } of [plain, narrow, fp8, others]) {
            model.dispose();
            await gw.backend.removeResource(resource);
        }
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

test("a composite op is its decomposition where every kernel that takes it costs Infinity, and kept where one of a finite cost does", async () => {
    gw.ops.define({
        "name": "third",
        "inputs": ["x"],
        "shape": ([x]) => x,
        "dtype": ([x]) => x,
        "decompose": (ops, [x]) => ops.div(x, 3)
    });
    const thirding = (name, supports, cost) => ({
        "op": "third", "backend": "js", name, "interfaceVersion": 1, "dtypes": ["float32"], "cost": () => cost, supports,
        "create": () => ({ "run": ([x], output) => output.data.map((_, i) => x.data[i] / 3) })
    });
    // A general kernel that says its decomposition runs faster everywhere: the op is lowered.
    gw.backend.registerKernel(thirding("plugin.third.slow", undefined, Infinity));
    const builtIn = await train(CPU.name, (x, ops) => ops.div(x, 3));
    const lowered = await train(CPU.name, (x, ops) => ops.third(x), { "keep": true });
    assert.ok(!lowered.model.plan().nodes.some((node) => node.op === "third"));
    assert.deepEqual(lowered.losses, builtIn.losses);
    lowered.model.dispose();
    await gw.backend.removeResource(lowered.resource);
    // One with limits and a finite cost keeps the op whole where it applies, beside the general one.
    gw.backend.registerKernel(thirding("plugin.third.rows", (node) => node.output.shape.at(-1) === 16, 0.01));
    const kept = await train(CPU.name, (x, ops) => ops.third(x), { "keep": true });
    assert.ok(kept.model.plan().nodes.some((node) => node.op === "third" && node.kernel === "plugin.third.rows"));
    assert.deepEqual(kept.losses, builtIn.losses);
    kept.model.dispose();
    await gw.backend.removeResource(kept.resource);
});

test("registerKernel() refuses a kernel written for another backend interface, or that is malformed", () => {
    const kernel = (fields) => ({ "op": "sqr", "backend": "js", "name": "plugin.sqr.other", "interfaceVersion": 1, "create": () => ({ "run": () => null }), ...fields });
    assert.equal(gw.backend.interfaceVersion, 1);
    assert.throws(() => gw.backend.registerKernel(kernel({ "interfaceVersion": 2 })), /was written for version 2 of the backend interface, but this version of GradWeaver implements version 1/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "interfaceVersion": undefined })), /declares no version of the backend interface/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "backend": "metal" })), /there is no backend "metal" that runs kernels/);
    // The other instance compiles a remote resource's steps with kernels of its own.
    assert.throws(() => gw.backend.registerKernel(kernel({ "backend": "remote" })), /no backend "remote" that runs kernels in this version of GradWeaver; there are "cuda", "vulkan", "webgpu", "webgl2", "webgl", "wasm", "js"/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "op": "nothing" })), /Unknown op "nothing"/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "requiresGpu": true })), /unknown field "requiresGpu"/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "dtypes": "float32" })), /"dtypes" must be an array of dtypes and entries \(\{ storage, compute, accumulate \}\), or a function/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "dtypes": ["float33"] })), /"float33" in "dtypes" is neither a dtype nor an entry with a "storage" dtype/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "dtypes": [{ "compute": "float32" }] })), /neither a dtype nor an entry with a "storage" dtype/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "dtypes": [{ "storage": "float32", "compute": "float33" }] })), /the "compute" dtype of an entry of "dtypes", "float33", is not a dtype/);
    assert.throws(() => gw.backend.registerKernel(kernel({ "dtypes": [{ "storage": "float32", "sum": "float64" }] })), /an entry of "dtypes" has "storage", "compute", "accumulate", not "sum"/);
    // A name is taken once. (This kernel costs too much to be chosen over the others.)
    gw.backend.registerKernel(kernel({ "name": "plugin.sqr.twice", "cost": () => 1000 }));
    assert.throws(() => gw.backend.registerKernel(kernel({ "name": "plugin.sqr.twice", "cost": () => 1000 })), /already registered/);
});

test("a kernel of a plugin for \"webgpu\" runs an op of one's own on the GPU", async (context) => {
    if (!(await gw.backend.isAvailable("webgpu"))) {
        context.skip("no WebGPU adapter");
        return;
    }
    gw.backend.registerKernel({
        "op": "sqr",
        "backend": "webgpu",
        "name": "plugin.sqr.wgsl",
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
    const gpu = await train("webgpu", (x, ops) => ops.sqr(x), { "keep": true });
    assert.ok(gpu.model.plan().nodes.some((node) => node.kernel === "plugin.sqr.wgsl"));
    const cpu = await train("js", (x, ops) => ops.sqr(x));
    gpu.losses.forEach((loss, epoch) => assert.ok(Math.abs(loss - cpu.losses[epoch]) < 1e-4, `epoch ${epoch}: ${loss} against ${cpu.losses[epoch]}`));
    gpu.model.dispose();
    await gw.backend.removeResource(gpu.resource);
});

test("a model with ops of one's own saves, loads and exports to PyTorch", async () => {
    const trained = await train(CPU.name, (x, ops) => ops.sqr(ops.isru(x)), { "keep": true });
    const loaded = await gw.model.import(await exportBytes(trained.model), { "resources": [trained.resource] });
    using probe = new gw.data.Tensor(samples.slice(0, 4).flatMap((sample) => sample.x), [4, 8]);
    const predicted = await loaded.predict(probe);
    assert.deepEqual(await predicted.data(), trained.predictions);
    predicted.dispose();
    loaded.dispose();
    // A composite op is written as its decomposition; a primitive one has no PyTorch counterpart.
    await assert.rejects(trained.model.export(() => {}, { "format": "pytorch" }), /op "sqr" has no PyTorch counterpart yet, and no decomposition/);
    trained.model.dispose();
    const composite = await train(CPU.name, (x, ops) => ops.isru(x), { "keep": true });
    const files = {};
    await composite.model.export((chunk, file) => {
        files[file] = Buffer.concat([files[file] ?? Buffer.alloc(0), chunk]);
    }, { "format": "pytorch" });
    assert.match(files["model.py"].toString(), /torch\.sqrt/);
    composite.model.dispose();
    await gw.backend.removeResource(composite.resource);
    await gw.backend.removeResource(trained.resource);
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
    assert.throws(() => gw.compiler.registerRewrite({ "name": "to-sqr", "replacement": "sqr", "match": () => null }), /must be a composite op/);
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
