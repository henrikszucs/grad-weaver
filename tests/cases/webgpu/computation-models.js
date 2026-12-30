// GPU cases: a model in a Computation, ops.predict() (src/ops/eager/predict.js;
// docs/plans/done/2026-12-30-models-in-computations.md). On a GPU it gives predict()'s values, and the
// CPU's within float32, its outputs on the resource; the input's gradient through it is the CPU's,
// a second derivative too; a model in bfloat16 runs its products in bfloat16, on the matrix units
// where the device has them; a step holds no copy of the weights, which it reads where the model
// keeps them, as fit() leaves them; and a model on the CPU refuses tensors on a GPU. They run on
// the backend of the devices they are given (`devices.backend`, default gpuBackend's), so that the
// WebGL cases run them too; each opens a resource of its own (`ownResource`).

import gw from "../../../src/index.js";
import { listKernels } from "../../../src/backend/kernels.js";
import { getResource } from "../../../src/backend/registry.js";
import { STEPS } from "../../../src/ops/eager/computation.js";
import { bothPredictions, inputsOf, numbers, trainedModel } from "../../helpers/computation-models.js";
import { countedMemory } from "../../helpers/held-memory.js";
import { exportBytes } from "../../helpers/models.js";
import { agree, caseList, check, gpuBackend, rejects, same } from "./checks.js";

export const { cases, add } = caseList();

const { Computation } = gw.ops;
const own = { "ownResource": true };
const backendOf = (devices) => devices.backend ?? gpuBackend.name;

// Runs `work(resource)` on a new resource of the cases' backend (with `extra` options of
// addResource()), removed afterwards.
async function onNewResource(devices, work, extra = {}) {
    const resource = await gw.backend.addResource({ "backend": backendOf(devices), "options": devices.options ?? {}, ...extra });
    try {
        return await work(resource);
    } finally {
        await gw.backend.removeResource(resource).catch(() => {});
    }
}

// The values of `tensors`, each disposed.
async function valuesOf(tensors) {
    const values = await Promise.all(tensors.map(async (tensor) => Array.from(await tensor.data())));
    tensors.forEach((tensor) => tensor.dispose());
    return values;
}

// A copy of `model` on the host's CPU: its file imported, its weights and statistics the same.
async function onCpu(model) {
    return gw.model.import(await exportBytes(model));
}

add("ops.predict() on a GPU gives predict()'s values and the CPU's within float32, its outputs on the resource", async (devices) => {
    await onNewResource(devices, async (resource) => {
        for (const kind of ["dense", "convolution", "attention", "recurrent", "two"]) {
            const model = await trainedModel(kind, { "resources": [resource] });
            const copy = await onCpu(model);
            try {
                // A batch of 1 on the host, moved by the Computation; one of 3 on the resource.
                for (const [batch, moved] of [[1, false], [3, true]]) {
                    const hosts = inputsOf(kind, batch, 7 + batch);
                    const given = moved ? await Promise.all(hosts.map((tensor) => tensor.to(resource))) : hosts;
                    const label = `${kind}, a batch of ${batch}`;
                    const gpu = await bothPredictions(model, given);
                    const cpu = await bothPredictions(copy, hosts);
                    same(gpu.resources, gpu.computed.map(() => resource), `${label}: the outputs' resources`);
                    gpu.computed.forEach((values, k) => {
                        agree(values, gpu.predicted[k], "float32", 1e-5, `${label}, output ${k}: predict()'s`);
                        agree(values, cpu.computed[k], "float32", 1e-4, `${label}, output ${k}: the CPU's`);
                    });
                    [...hosts, ...(moved ? given : [])].forEach((tensor) => tensor.dispose());
                }
            } finally {
                await model.dispose();
                await copy.dispose();
            }
        }
    });
}, own);

// The sum of sin() of every output of `model` on the call's values: a loss that reads them all.
function lossOf(ops, model, given) {
    const outputs = ops.predict(model, given);
    return outputs.map((output) => ops.reduceSum(ops.sin(output))).reduce((sum, each) => ops.add(sum, each));
}

add("the input's gradient through ops.predict() on a GPU is the CPU's, a gradient penalty's second derivative too", async (devices) => {
    await onNewResource(devices, async (resource) => {
        for (const kind of ["dense", "convolution", "attention", "recurrent", "two"]) {
            const model = await trainedModel(kind, { "resources": [resource] });
            const copy = await onCpu(model);
            // The loss and its gradients; for a model of one input, the gradient of the squared
            // norm of the input's gradient (a gradient penalty's) as well.
            const callOf = (of) => (ops, ...given) => {
                const gradients = ops.gradients(lossOf(ops, of, given), given);
                const penalty = given.length === 1 ? ops.gradients(ops.reduceSum(ops.square(gradients[0])), given) : [];
                return [lossOf(ops, of, given), ...gradients, ...penalty];
            };
            const onGpu = new Computation({ "models": [model], "call": callOf(model) });
            const onHost = new Computation({ "models": [copy], "call": callOf(copy) });
            const hosts = inputsOf(kind, 3, 40);
            try {
                const results = await onGpu.run(hosts);
                results.forEach((result, k) => check(result.resource === resource, `${kind}: result ${k} is on the resource, not ${result.resource}`));
                const actual = await valuesOf(results);
                const expected = await valuesOf(await onHost.run(hosts));
                actual.forEach((values, k) => agree(values, expected[k], "float32", 1e-4, `${kind}, result ${k}`));
            } finally {
                hosts.forEach((tensor) => tensor.dispose());
                onGpu.dispose();
                onHost.dispose();
                await model.dispose();
                await copy.dispose();
            }
        }
    });
}, own);

// The kernel of `op` on the matrix units for `dtype`, where the backend has one and the device of
// `resource` the features it requires; else null.
function matricesOf(backend, resource, op, dtype) {
    const { device } = getResource(resource);
    const matrices = listKernels(backend, op).find((kernel) => kernel.name.endsWith(`.${dtype}Matrices`));
    return matrices !== undefined && matrices.requires.every((feature) => device.features?.has(feature)) ? matrices.name : null;
}

// A plan's units as text: op, dtype and kernel of each, the kept part's after the rest's.
const unitsOf = (plan) => [...plan.nodes, ...plan.kept].map((node) => `${node.op} ${node.dtype} ${node.kernel}`);

// A model of a convolution and dense layers in bfloat16, at sizes that the matrix units take, and
// without an optimizer, so that plan() shows its prediction step, at a batch of 1 (that of the last
// training step, which it has none of).
add("a model in bfloat16 on a GPU: ops.predict() compiles to predict()'s kernels, the matrix units where the device has them, and gives its values", async (devices) => {
    const backend = backendOf(devices);
    await onNewResource(devices, async (resource) => {
        const { layers } = gw;
        const input = new layers.Input({ "shape": [8, 8, 16], "dtype": "bfloat16" });
        const convolved = new layers.Conv2D({ "filters": 32, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
        const hidden = new layers.Dense({ "units": 64, "activation": "tanh" }).connect(new layers.Flatten().connect(convolved));
        const output = new layers.Dense({ "units": 16 }).connect(hidden);
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "resources": [resource], "compile": { "precision": "bfloat16" } });
        const x = new gw.data.Tensor(numbers(32 * 8 * 8 * 16, 21), [32, 8, 8, 16], { "dtype": "bfloat16" });
        const one = new gw.data.Tensor(numbers(8 * 8 * 16, 22), [1, 8, 8, 16], { "dtype": "bfloat16" });
        const computation = new Computation({ "models": [model], "call": (ops, v) => ops.predict(model, v) });
        try {
            (await computation.run([one])).dispose();
            same(unitsOf(computation[STEPS].steps()[0].executable.plan()), unitsOf(model.plan()), "the Computation's step beside predict()'s, at a batch of 1");
            const computed = await computation.run([x]);
            const predicted = await model.predict(x);
            same([computed.dtype, computed.resource], [predicted.dtype, resource], "the output's dtype and resource");
            const [actual, expected] = await valuesOf([computed, predicted]);
            agree(actual, expected, "float32", 1e-2, "predict()'s values");
            const plan = computation[STEPS].steps()[1].executable.plan();
            for (const op of ["conv2d", "matmul"]) {
                const matrices = matricesOf(backend, resource, op, "bfloat16");
                if (matrices !== null) {
                    check(plan.nodes.some((node) => node.kernel === matrices), `${op} on the matrix units: ${unitsOf(plan).join("; ")}`);
                }
            }
        } finally {
            [x, one].forEach((tensor) => tensor.dispose());
            computation.dispose();
            await model.dispose();
        }
    });
}, own);

// What a step holds: the memory the backend counts where it is made and freed (helpers/held-memory.js)
// on "webgpu", "vulkan" and "cuda", else the bytes the library asks for (gw.memory()). The weights
// are larger than "vulkan"'s and "cuda"'s blocks (64 MiB), which a step's new values may take one of.
add("a Computation of a model on a GPU holds no copy of its weights", async (devices) => {
    const backend = backendOf(devices);
    const counter = ["webgpu", "vulkan", "cuda"].includes(backend) ? await countedMemory(backend) : null;
    const [rows, units] = backend === "vulkan" || backend === "cuda" ? [6144, 4096] : [1024, 1024];
    const weights = rows * units * 4;
    try {
        await onNewResource(devices, async (resource) => {
            const held = () => (counter === null ? gw.memory().bytes[resource] ?? 0 : counter.held());
            const input = new gw.layers.Input({ "shape": [rows] });
            const output = new gw.layers.Dense({ units, "useBias": false }).connect(input);
            const model = await gw.model.create({ "inputs": [input], "outputs": [output], "resources": [resource] });
            const host = new gw.data.Tensor(new Float32Array(2 * rows).fill(0.5), [2, rows]);
            const x = await host.to(resource);
            host.dispose();
            const computation = new Computation({ "models": [model], "call": (ops, v) => ops.predict(model, v) });
            try {
                const expected = await model.predict(x);
                const before = held();
                for (let run = 0; run < 3; run++) {
                    const result = await computation.run([x]);
                    agree(Array.from(await result.data()), Array.from(await expected.data()), "float32", 1e-5, `run ${run}: predict()'s values`);
                    result.dispose();
                }
                const grown = held() - before;
                check(grown < weights, `the Computation's step holds ${grown} bytes more, the weights ${weights}`);
                const [step] = computation[STEPS].steps();
                check(step.executable.heldBytes < weights, `its executable holds ${step.executable.heldBytes} bytes, the weights ${weights}`);
                expected.dispose();
            } finally {
                x.dispose();
                computation.dispose();
                await model.dispose();
            }
        }, counter?.options ?? {});
    } finally {
        counter?.restore();
    }
}, own);

add("each run of ops.predict() on a GPU reads the weights as fit() and setWeights() leave them, in one step", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const model = await trainedModel("convolution", { "resources": [resource] });
        const computation = new Computation({ "models": [model], "call": (ops, x) => ops.predict(model, x) });
        const [x] = inputsOf("convolution", 2, 5);
        const both = async (label) => {
            const [computed, predicted] = await valuesOf([await computation.run([x]), await model.predict(x)]);
            agree(computed, predicted, "float32", 1e-5, label);
            return computed;
        };
        try {
            const first = await both("before fit()");
            const start = await model.getWeights();
            // Four images, each its target all ones: batch normalization's statistics move too.
            const dataset = new gw.data.Dataset(async (k) => ({
                "x": new gw.data.Tensor(numbers(72, 9 + k), [6, 6, 2]),
                "y": new gw.data.Tensor([1, 1, 1], [3])
            }), { "batch": 2 });
            dataset.add(0, 1, 2, 3);
            await model.fit(dataset, { "epochs": 1 });
            const trained = await both("after fit()");
            check(trained.some((value, k) => value !== first[k]), "fit() moved the outputs");
            await model.setWeights(start);
            Object.values(start).forEach((tensor) => tensor.dispose());
            agree(await both("after setWeights()"), first, "float32", 1e-5, "the weights set back: the first run's outputs");
            same(computation[STEPS].size, 1, "steps compiled for three runs");
        } finally {
            x.dispose();
            computation.dispose();
            await model.dispose();
        }
    });
}, own);

add("a model on the CPU refuses tensors on a GPU, and a Computation named to a GPU refuses a model on the CPU", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const model = await trainedModel("dense");
        const host = inputsOf("dense", 2, 3)[0];
        const there = await host.to(resource);
        const unnamed = new Computation({ "models": [model], "call": (ops, x) => ops.predict(model, x) });
        const named = new Computation({ "models": [model], resource, "call": (ops, x) => ops.predict(model, x) });
        try {
            await rejects(unnamed.run([there]), (error) => error instanceof TypeError && error.message.includes(`on resource "${resource}"`) && error.message.includes("to("), "tensors on a GPU, the model on the CPU");
            await rejects(named.run([host]), (error) => error instanceof TypeError && error.message.includes(`runs on resource "${resource}"`) && error.message.includes("where they are"), "a Computation named to a GPU");
        } finally {
            [host, there].forEach((tensor) => tensor.dispose());
            unnamed.dispose();
            named.dispose();
            await model.dispose();
        }
    });
}, own);
