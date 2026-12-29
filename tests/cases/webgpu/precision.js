// GPU cases: dtypes as kernels declare them and as a model asks for them. A kernel that declares
// float32 runs a float the device stores in float32 (bfloat16), cast around: its result rounded by
// the backend's `cast` (src/backend/kernel-dtypes.js); and compile.precision is its uniform plan
// applied by hand, bit for bit on the same GPU, as on the CPU (tests/unit/model/precision-compile.test.js).
// They run on the backend of the devices they are given (`devices.backend`, default gpuBackend's: "webgpu", or "vulkan" and "cuda", which run them too), so
// that the WebGL cases run them too.

import gw from "../../../src/index.js";
import { listKernels, registerKernel } from "../../../src/backend/kernels.js";
import { getDType } from "../../../src/core/dtype/index.js";
import { BATCH } from "../../../src/core/graph/batch.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { DeviceVariableStore, VariableStore } from "../../../src/core/runtime/variables/index.js";
import { Random } from "../../../src/core/random.js";
import { defineReferenceKernel, getReferenceKernel } from "../../../src/ops/reference/index.js";
import { defineOp } from "../../../src/ops/registry.js";
import { caseList, check, compare, gpuBackend, newGraph, same, skipCase } from "./checks.js";
import { arrayDataset, waveSamples } from "../../helpers/models.js";

export const { cases, add } = caseList();

const backendOf = (devices) => devices.backend ?? gpuBackend.name;

// A product that only the GPUs have a kernel for, which declares float32 alone: their kernel of
// "mul", as a plugin's kernel might be.
defineOp({ "name": "testGpuProduct", "inputs": ["a", "b"], "shape": ([a]) => a, "dtype": ([a]) => a });
defineReferenceKernel("testGpuProduct", ([a, b], attrs, output) => {
    const result = output.data ?? new (getDType(output.dtype).array)(a.data.length);
    for (let i = 0; i < a.data.length; i++) {
        result[i] = a.data[i] * b.data[i];
    }
    return result;
});
// The backend's own mul, found as the case runs: "vulkan" and "cuda" may register theirs after
// this module has loaded.
for (const backend of ["webgpu", "webgl2", "webgl", "vulkan", "cuda"]) {
    registerKernel({ "op": "testGpuProduct", backend, "name": `${backend}.testGpuProduct.f32`, "dtypes": ["float32"], "create": (node, device) => listKernels(backend, "mul")[0].create(node, device) });
}

add("a kernel of float32 runs a bfloat16 node cast around, its result rounded to bfloat16", async (devices) => {
    const backend = backendOf(devices);
    // A device that stores bfloat16 in float32: "vulkan" with 16-bit storage and "cuda" hold it in
    // 16 bits, which a kernel of float32 does not read (the device opened without features does).
    const device = [devices.device, devices.plain].find((each) => each !== undefined && each.storageDType("bfloat16") === "float32");
    if (device === undefined) {
        skipCase(`"${backend}" holds bfloat16 in 16 bits here, which a kernel of float32 does not read`);
    }
    const { graph, ops } = newGraph();
    const narrow = (name) => ops.cast(ops.input(name, [BATCH, 8]), "bfloat16");
    // Read as float32 on the GPU, where a result not rounded would show (reading one back rounds it).
    const fetches = [ops.cast(ops.testGpuProduct(narrow("a"), narrow("b")), "float32")];
    // Products of bfloat16 values, exact in float32, most of which bfloat16 does not hold.
    const random = new Random(7, "cast around");
    const values = () => Array.from({ "length": 32 }, () => random.normal() * 10);
    const feeds = { "a": [values(), [4, 8]], "b": [values(), [4, 8]] };
    const [products] = await compare(device, graph, { fetches }, feeds, { backend, "exact": true });
    const bits = new Float32Array(products);
    check(new Uint32Array(bits.buffer).every((word) => (word & 0xffff) === 0), "every product is a bfloat16");
    const executable = new Executable(graph, { fetches }, { backend, "device": device });
    try {
        const line = executable.plan(4).nodes.find((node) => node.op === "testGpuProduct");
        same([line.kernel, line.dtype, line.computeDType], [`${backend}.testGpuProduct.f32`, "bfloat16", "float32"], "plan() shows the kernel and its float32");
    } finally {
        executable.dispose();
    }
});

// The model of the compile.precision cases: two Dense layers around a LayerNormalization.
function modelOf(resource, compile) {
    const input = new gw.layers.Input({ "shape": [8] });
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 16, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
    const layered = new gw.layers.LayerNormalization({ "name": "layered" }).connect(hidden);
    const output = new gw.layers.Dense({ "name": "scores", "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(layered);
    return gw.model.create({
        "inputs": [input], "outputs": [output], "resources": [resource], compile, "metrics": [new gw.metrics.MeanAbsoluteError()],
        "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
}

// What a model gives: an evaluation and predictions with its weights and with their masters, then
// the losses of two epochs of training and the predictions after them.
async function resultsOf(model) {
    const samples = waveSamples(64, 3);
    const dataset = () => arrayDataset(samples, { "batch": 16 });
    const input = new gw.data.Tensor(samples.slice(0, 4).flatMap((sample) => sample.x), [4, 8]);
    const predicted = async (options) => {
        const output = await model.predict(input, options);
        const result = { "values": Array.from(await output.data()), "dtype": output.dtype };
        output.dispose();
        return result;
    };
    try {
        const results = { "evaluation": await model.evaluate(dataset()), "predictions": await predicted() };
        results.masters = await predicted({ "weights": "master" });
        results.training = (await model.fit(dataset(), { "epochs": 2 })).map((log) => log.losses.train[0]);
        results.trained = await predicted();
        return results;
    } finally {
        input.dispose();
    }
}

// The uniform plan of `dtype` for a model, by hand: every weight and layer output in float32.
function uniformOf(model, dtype) {
    const plan = gw.precision.planOf(model);
    const narrowed = (part) => Object.fromEntries(Object.entries(part).filter(([, each]) => each === "float32").map(([name]) => [name, dtype]));
    return { "weights": narrowed(plan.weights), "activations": narrowed(plan.activations) };
}

add("compile.precision is its uniform plan applied by hand, bit for bit on the GPU", async (devices) => {
    const gpu = await gw.backend.addResource({ "backend": backendOf(devices) });
    try {
        for (const precision of ["float16", "bfloat16"]) {
            const plain = await modelOf(gpu);
            const byHand = await gw.precision.apply(plain, uniformOf(plain, precision));
            const model = await modelOf(gpu, { precision });
            try {
                same(Object.values(gw.precision.planOf(model).weights), Object.values(gw.precision.planOf(byHand).weights), `${precision}: the plan's weights`);
                check(Object.values(gw.precision.planOf(model).weights).every((dtype) => dtype === precision), `${precision}: every weight narrowed`);
                const [given, made] = [await resultsOf(byHand), await resultsOf(model)];
                check(JSON.stringify(made) === JSON.stringify(given), `${precision}: the results differ: ${JSON.stringify(made).slice(0, 300)} and ${JSON.stringify(given).slice(0, 300)}`);
                check(made.training.every(Number.isFinite) && made.predictions.dtype === precision, `${precision}: trains, and predicts in it`);
            } finally {
                for (const each of [plain, byHand, model]) {
                    await each.dispose();
                }
            }
        }
    } finally {
        await gw.backend.removeResource(gpu);
    }
});

// An op that only the CPU backends have a kernel for: a half of x, exact, so that the host reads a
// value of the GPU for work of its own (compile.fallback).
defineOp({ "name": "testHalvedOnHost", "inputs": ["x"], "shape": ([x]) => x, "dtype": ([x]) => x });
defineReferenceKernel("testHalvedOnHost", ([x], attrs, output) => {
    const result = output.data ?? new (getDType(output.dtype).array)(x.data.length);
    for (let i = 0; i < x.data.length; i++) {
        result[i] = x.data[i] / 2;
    }
    return result;
});
registerKernel({ "op": "testHalvedOnHost", "backend": "js", "name": "js.testHalvedOnHost.test", "create": (node) => ({ "run": (inputs, output) => getReferenceKernel("testHalvedOnHost")(inputs, node.attrs, output) }) });

// 32 float32 numbers that give bfloat16's special values: zeros, infinities, its largest value and
// float32's beyond it, ties, NaNs of either sign and with payloads (one in the low half alone,
// which a bfloat16 does not hold), and numbers of a seed. Not float32's subnormal numbers, which a
// GPU may treat as zero (roundingInputs() in checks.js).
function bfloat16Inputs(nans) {
    const numbers = [0, -0, Infinity, -Infinity, 3.3895313892515355e38, 3.4028234663852886e38, -3.4028234663852886e38, 1, -1, 1 + 2 ** -8, 1 + 3 * 2 ** -8, -(2 ** -126)];
    const random = new Random(8, "bfloat16 codes");
    const values = Float32Array.from({ "length": 32 }, (_, i) => (i < numbers.length ? numbers[i] : random.normal() * 10));
    // Written as bits: a NaN read as a number need not keep its payload.
    if (nans) {
        new Uint32Array(values.buffer).set([0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001, 0x7fa00000], numbers.length);
    }
    return values;
}

// A result of bfloat16 that the host reads for nothing else is read as the codes the device holds
// it in, where it holds them ("vulkan" and "cuda" with 16-bit storage: read()'s `codes`), a NaN of
// either sign made the quiet NaN; one the host reads for its own work too is read as numbers. The
// bytes are the interpreter's either way (docs/plans/done/2026-12-29-faster-bfloat16-starts.md).
add("bfloat16 results read back as the device's codes have the interpreter's bytes", async (devices) => {
    const backend = backendOf(devices);
    for (const target of [devices.device, devices.plain].filter((each) => each !== undefined)) {
        const asked = [];
        const device = new Proxy(target, {
            get(real, key) {
                if (key === "read") {
                    return (buffer, dtype, count, codes) => {
                        asked.push(codes === true);
                        return real.read(buffer, dtype, count, codes);
                    };
                }
                const value = Reflect.get(real, key, real);
                return typeof value === "function" ? value.bind(real) : value;
            }
        });
        const { graph, ops } = newGraph();
        const narrow = ops.cast(ops.input("x", [BATCH, 16]), "bfloat16");
        const magnitude = ops.abs(narrow);
        // The cast and its negation are read for themselves alone, the magnitude for the host's half too.
        const fetches = [narrow, ops.neg(narrow), magnitude, ops.testHalvedOnHost(magnitude)];
        // WebGL 1 does not promise NaN.
        const x = new gw.data.Tensor(bfloat16Inputs(backend !== "webgl"), [2, 16]);
        const executable = new Executable(graph, { fetches }, { backend, device, "fallback": { "resource": "cpu", "backend": "js" } });
        const variables = new DeviceVariableStore(graph, device);
        try {
            for (let round = 0; round < 2; round++) {
                const expected = run(graph, { "feeds": { x }, fetches, "variables": new VariableStore(graph) });
                const actual = await executable.run({ "feeds": { x }, variables });
                for (const [index, tensor] of actual.entries()) {
                    same(Array.from(await tensor.bytes()), Array.from(await expected[index].bytes()), `round ${round}, the bytes of fetch ${index}`);
                }
                [...actual, ...expected].forEach((tensor) => tensor.dispose());
            }
            const codes = target.storageDType("bfloat16") === "bfloat16";
            same(asked.filter((each) => each).length, codes ? 4 : 0, "the reads of codes, two a run where the device holds bfloat16 in 16 bits");
            check(asked.some((each) => !each), "the magnitude, which the host halves, is read as numbers");
        } finally {
            executable.dispose();
            variables.dispose();
            x.dispose();
        }
    }
});
