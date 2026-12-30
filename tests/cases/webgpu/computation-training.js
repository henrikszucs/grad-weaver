// GPU cases: a training loop of one's own over a model in a Computation (ops.predict() of the
// training pass, ops.weights(), ops.loss(), ops.update(); docs/plans/done/2026-12-30-training-loops-over-models.md).
// On a GPU, a loop that writes fit()'s step out leaves the weights and the optimizer's state of
// fit()'s step on the GPU and of the loop on the CPU, within float32; a model in bfloat16 runs its
// products on the matrix units where the device has them; the loop's step holds no more than
// fit()'s, no copy of the weights or of the optimizer's state; and predict() after a loop
// runs its kept work again. They run on the backend of the devices they are given
// (`devices.backend`, default gpuBackend's), so that the WebGL cases run them too; each opens a
// resource of its own (`ownResource`).

import gw from "../../../src/index.js";
import { listKernels } from "../../../src/backend/kernels.js";
import { getResource } from "../../../src/backend/registry.js";
import { STEPS } from "../../../src/ops/eager/computation.js";
import { numbers } from "../../helpers/computation-models.js";
import { countedMemory } from "../../helpers/held-memory.js";
import { exportBytes } from "../../helpers/models.js";
import { batchesOf, disposeBatches, fitOn, loopOf, loopOn, modelOf, trainingState } from "../../helpers/training-loops.js";
import { agree, caseList, check, gpuBackend, same } from "./checks.js";

export const { cases, add } = caseList();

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

// Copies of `model` from one checkpoint of it (its optimizer's state too), one on each of `places`
// (a resource's id, or null for the host's CPU); `model` is disposed.
async function copiesOn(model, places) {
    const bytes = await exportBytes(model, { "optimizer": true });
    await model.dispose();
    return Promise.all(places.map((place) => gw.model.import(bytes, place === null ? {} : { "resources": [place] })));
}

// Asserts that two models keep the same variables within `tolerance` (agree()'s), and the same count.
async function trainedAlike(actual, expected, tolerance, label) {
    const [a, e] = [await trainingState(actual), await trainingState(expected)];
    same(a.step, e.step, `${label}: the count of training steps`);
    same(Object.keys(a.variables), Object.keys(e.variables), `${label}: the variables`);
    for (const [name, values] of Object.entries(e.variables)) {
        agree(Array.from(a.variables[name]), Array.from(values), "float32", tolerance, `${label}, "${name}"`);
    }
}

// SGD with momentum: its steps follow the gradients' values, which a GPU calculates within float32
// of the CPU's (the first steps of Adam follow their signs alone).
const sgd = () => new gw.optimizers.SGD({ "learningRate": 0.05, "momentum": 0.9 });

add("a loop on a GPU leaves fit()'s weights and optimizer state on the GPU and the CPU's loop's, within float32: dense, a convolution with batch normalization, attention, an LSTM", async (devices) => {
    await onNewResource(devices, async (resource) => {
        for (const kind of ["dense", "convolution", "attention", "recurrent"]) {
            const [fitted, looped, onCpu] = await copiesOn(await modelOf(kind, { "optimizer": sgd() }), [resource, resource, null]);
            const batches = await batchesOf(onCpu, kind, { "count": 3, "batch": 4 });
            try {
                await fitOn(fitted, batches);
                const losses = await loopOn(looped, batches);
                const expected = await loopOn(onCpu, batches);
                agree(losses, expected, "float32", 1e-4, `${kind}: the losses beside the CPU's`);
                await trainedAlike(looped, fitted, 1e-4, `${kind}: beside fit() on the GPU`);
                await trainedAlike(looped, onCpu, 1e-4, `${kind}: beside the CPU's loop`);
            } finally {
                disposeBatches(batches);
                await Promise.all([fitted.dispose(), looped.dispose(), onCpu.dispose()]);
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

// A plan's units as text: op, dtype and kernel of each.
const unitsOf = (plan) => [...plan.nodes, ...plan.kept].map((node) => `${node.op} ${node.dtype} ${node.kernel}`);

add("a loop of a model in bfloat16 on a GPU runs its products on the matrix units where the device has them, and follows the CPU's loop", async (devices) => {
    const backend = backendOf(devices);
    await onNewResource(devices, async (resource) => {
        const { layers } = gw;
        const input = new layers.Input({ "shape": [8, 8, 16], "dtype": "bfloat16" });
        const convolved = new layers.Conv2D({ "filters": 32, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
        const hidden = new layers.Dense({ "units": 64, "activation": "tanh" }).connect(new layers.Flatten().connect(convolved));
        const output = new layers.Dense({ "units": 16 }).connect(hidden);
        const made = await gw.model.create({
            "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()],
            "optimizer": new gw.optimizers.SGD({ "learningRate": 0.01 }), "compile": { "precision": "bfloat16" }
        });
        const [model, onCpu] = await copiesOn(made, [resource, null]);
        const x = new gw.data.Tensor(numbers(32 * 8 * 8 * 16, 31), [32, 8, 8, 16], { "dtype": "bfloat16" });
        const y = new gw.data.Tensor(numbers(32 * 16, 32), [32, 16]);
        const loop = loopOf(model, 1);
        const onHost = loopOf(onCpu, 1);
        try {
            const [losses] = await valuesOf(await loop.run([x, y]));
            const [expected] = await valuesOf(await onHost.run([x, y]));
            agree(losses, expected, "float32", 2e-2, "the loss beside the CPU's");
            const plan = loop[STEPS].steps()[0].executable.plan();
            for (const op of ["conv2d", "matmul"]) {
                const matrices = matricesOf(backend, resource, op, "bfloat16");
                if (matrices !== null) {
                    check(plan.nodes.some((node) => node.kernel === matrices), `${op} on the matrix units: ${unitsOf(plan).join("; ")}`);
                }
            }
            await trainedAlike(model, onCpu, 1e-2, "beside the CPU's loop");
        } finally {
            [x, y].forEach((tensor) => tensor.dispose());
            loop.dispose();
            onHost.dispose();
            await Promise.all([model.dispose(), onCpu.dispose()]);
        }
    });
}, own);

// What a model holds: the memory the backend counts where it is made and freed (helpers/held-memory.js)
// on "webgpu", "vulkan" and "cuda", else the bytes the library asks for (gw.memory()). Its weights
// and its optimizer's state are made as it first trains, so each of two models is measured from its
// creation: one trained by fit(), one by a loop, which would hold more by the weights (larger than
// "vulkan"'s and "cuda"'s blocks, 64 MiB) or twice them (Adam's state) for a copy of either.
add("a model trained by a loop on a GPU holds no more than one trained by fit(): no copy of the weights or of the optimizer's state", async (devices) => {
    const backend = backendOf(devices);
    const counter = ["webgpu", "vulkan", "cuda"].includes(backend) ? await countedMemory(backend) : null;
    const [rows, units] = backend === "vulkan" || backend === "cuda" ? [6144, 4096] : [1024, 1024];
    const weights = rows * units * 4;
    try {
        await onNewResource(devices, async (resource) => {
            const held = () => (counter === null ? gw.memory().bytes[resource] ?? 0 : counter.held());
            const create = () => {
                const input = new gw.layers.Input({ "shape": [rows] });
                const output = new gw.layers.Dense({ units, "useBias": false }).connect(input);
                return gw.model.create({
                    "inputs": [input], "outputs": [output], "resources": [resource],
                    "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 1e-3 })
                });
            };
            const x = new gw.data.Tensor(new Float32Array(2 * rows).fill(0.5), [2, rows]);
            const y = new gw.data.Tensor(new Float32Array(2 * units).fill(0.25), [2, units]);
            const dataset = new gw.data.Dataset(async () => ({ "x": new gw.data.Tensor(new Float32Array(rows).fill(0.5), [rows]), "y": new gw.data.Tensor(new Float32Array(units).fill(0.25), [units]) }), { "batch": 2 });
            dataset.add(0, 1);
            const models = [];
            let loop = null;
            try {
                let start = held();
                models.push(await create());
                await models[0].fit(dataset, { "epochs": 1 });
                const byFit = held() - start;
                start = held();
                models.push(await create());
                loop = loopOf(models[1], 1);
                for (let run = 0; run < 3; run++) {
                    await valuesOf(await loop.run([x, y]));
                }
                const byLoop = held() - start;
                check(byLoop <= byFit + weights / 4, `the model trained by a loop holds ${byLoop} bytes, the one trained by fit() ${byFit}, the weights ${weights}`);
                same((await trainingState(models[1])).step, 3, "the count of training steps");
            } finally {
                [x, y].forEach((tensor) => tensor.dispose());
                loop?.dispose();
                await Promise.all(models.map((model) => model.dispose()));
            }
        }, counter?.options ?? {});
    } finally {
        counter?.restore();
    }
}, own);

add("predict() after a loop on a GPU runs its kept work again: a model in bfloat16 predicts what a copy of it that has not run predicts", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const compile = { "precision": "bfloat16" };
        const [model, onCpu] = await copiesOn(await modelOf("convolution", { compile, "optimizer": new gw.optimizers.SGD({ "learningRate": 0.2 }) }), [resource, null]);
        const batches = await batchesOf(onCpu, "convolution", { "count": 2, "batch": 4 });
        let fresh = null;
        try {
            // What the model keeps of its weights, made before the loop.
            const [before] = await valuesOf(await model.predict(batches[0].x));
            await loopOn(model, batches);
            const [after] = await valuesOf(await model.predict(batches[0].x));
            check(after.some((value, k) => Math.abs(value - before[k]) > 1e-2), "the loop moved the outputs");
            fresh = await gw.model.import(await exportBytes(model), { "resources": [resource] });
            const [expected] = await valuesOf(await fresh.predict(batches[0].x));
            agree(after, expected, "float32", 1e-6, "predict() after the loop beside a copy's");
        } finally {
            disposeBatches(batches);
            await Promise.all([model.dispose(), onCpu.dispose(), fresh?.dispose()]);
        }
    });
}, own);
