// GPU cases: a model inside another, a Nested layer (docs/plans/done/2026-12-31-nested-models.md).
// A held model on the CPU is copied into an outer model on a GPU exactly, which predicts and trains
// within float32 of the same outer model on the CPU, for every kind of network; frozen under a new
// last layer (held on a GPU too), its weights and averages stay, bit for bit, without state of the
// optimizer; in bfloat16 its products run on the matrix units where the device has them; frozen,
// its training step holds no more than its prediction and the new layer's training, and keeps the
// casts of its weights. They run on the backend of the devices given (`devices.backend`, default
// gpuBackend's), so that the WebGL cases run them too; each opens a resource of its own.

import gw from "../../../src/index.js";
import { listKernels } from "../../../src/backend/kernels.js";
import { getResource } from "../../../src/backend/registry.js";
import { onRetired } from "../../../src/core/runtime/variables/stamps.js";
import { inputsOf, numbers, trainedModel } from "../../helpers/computation-models.js";
import { countedMemory } from "../../helpers/held-memory.js";
import { nestedModel, predictionsOf, weightsOf } from "../../helpers/nested-models.js";
import { batchesOf, disposeBatches, fitOn, trainingState } from "../../helpers/training-loops.js";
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

// SGD with momentum: its steps follow the gradients' values, which a GPU calculates within float32
// of the CPU's (the first steps of Adam follow their signs alone).
const sgd = () => new gw.optimizers.SGD({ "learningRate": 0.05, "momentum": 0.9 });

// A new last layer "head" of `units` over a Nested layer, for nestedModel().
const headOf = (units) => (layer) => new gw.layers.Dense({ "name": "head", units }).connect(layer);

// Gives `to` the weights of `from` that are not the held model's (a new last layer's), masters too.
async function sameHead(from, to) {
    const weights = await from.getWeights({ "weights": "master" });
    const heads = Object.fromEntries(Object.entries(weights).filter(([name]) => !name.startsWith("held/")));
    if (Object.keys(heads).length > 0) {
        await to.setWeights(heads);
    }
    Object.values(weights).forEach((tensor) => tensor.dispose());
}

// Two outer models of one Nested layer over `held`, with the layer's `options` and `create()`'s
// options of nestedModel() (a function, so that each gets an optimizer of its own): { onGpu, onCpu },
// the first on `resource`, its new last layer given the second's weights.
async function onBoth(held, options, create, resource) {
    const onCpu = await nestedModel(held, options, create());
    const onGpu = await nestedModel(held, options, { ...create(), "resources": [resource] });
    await sameHead(onCpu, onGpu);
    return { onGpu, onCpu };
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

// Asserts that `model` holds the weights `before` (weightsOf() of the held model), each under
// `prefix`, bit for bit.
async function holdsAsBefore(model, before, label, prefix = "held/") {
    const weights = await weightsOf(model);
    for (const [name, values] of Object.entries(before)) {
        same(Array.from(weights[prefix + name]), Array.from(values), `${label}: "${prefix}${name}"`);
    }
}

add("a held model on the CPU is copied into an outer model on a GPU exactly, which predicts and trains as the same outer model on the CPU, within float32: dense, a convolution with batch normalization, attention, an LSTM, two inputs and outputs", async (devices) => {
    await onNewResource(devices, async (resource) => {
        for (const kind of ["dense", "convolution", "attention", "recurrent", "two"]) {
            const held = await trainedModel(kind);
            const before = await weightsOf(held);
            const { onGpu, onCpu } = await onBoth(held, {}, () => ({ "optimizer": sgd() }), resource);
            const inputs = inputsOf(kind, 4, 7);
            const batches = await batchesOf(onCpu, kind, { "count": 3, "batch": 4 });
            try {
                await holdsAsBefore(onGpu, before, `${kind}: copied to the GPU`);
                const [predicted, expected] = [await predictionsOf(onGpu, inputs), await predictionsOf(held, inputs)];
                same(predicted.length, expected.length, `${kind}: the outputs`);
                predicted.forEach((values, output) => agree(Array.from(values), Array.from(expected[output]), "float32", 1e-4, `${kind}: output ${output} beside the held model's on the CPU`));
                await fitOn(onGpu, batches);
                await fitOn(onCpu, batches);
                await trainedAlike(onGpu, onCpu, 1e-4, `${kind}: beside the CPU`);
                await holdsAsBefore(held, before, `${kind}: the held model as it was`, "");
            } finally {
                inputs.forEach((tensor) => tensor.dispose());
                disposeBatches(batches);
                await Promise.all([onGpu.dispose(), onCpu.dispose(), held.dispose()]);
            }
        }
    });
}, own);

add("frozen under a new last layer, a held model on a GPU gives its weights to outer models there and on the CPU, which keep them and batch normalization's averages bit for bit, without state of the optimizer, and train the new layer alike", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const held = await trainedModel("convolution", { "resources": [resource] });
        const before = await weightsOf(held);
        const { onGpu, onCpu } = await onBoth(held, { "trainable": false }, () => ({ "optimizer": sgd(), "head": headOf(3) }), resource);
        const batches = await batchesOf(onCpu, "convolution", { "count": 3, "batch": 4 });
        try {
            await fitOn(onGpu, batches);
            await fitOn(onCpu, batches);
            await trainedAlike(onGpu, onCpu, 1e-4, "beside the CPU");
            await holdsAsBefore(onGpu, before, "trained on the GPU");
            const names = Object.keys((await trainingState(onGpu)).variables);
            same(names.filter((name) => name.startsWith("optimizer/held/")), [], "no state of the optimizer for the frozen weights");
            check(names.some((name) => name.startsWith("optimizer/head/")), `the new layer's state of the optimizer: ${names.join(", ")}`);
        } finally {
            disposeBatches(batches);
            await Promise.all([onGpu.dispose(), onCpu.dispose(), held.dispose()]);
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

// A plan's units as text: op, layer, dtype and kernel of each.
const unitsOf = (units) => units.map((node) => `${node.op} ${node.layer} ${node.dtype} ${node.kernel}`);

add("an outer model in bfloat16 on a GPU runs the held model's products on the matrix units where the device has them, and trains as on the CPU", async (devices) => {
    const backend = backendOf(devices);
    await onNewResource(devices, async (resource) => {
        const { layers } = gw;
        const input = new layers.Input({ "shape": [8, 8, 16] });
        const convolved = new layers.Conv2D({ "name": "conv", "filters": 32, "kernelSize": 3, "padding": "same", "activation": "relu" }).connect(input);
        const top = new layers.Dense({ "name": "dense", "units": 64, "activation": "tanh" }).connect(new layers.Flatten().connect(convolved));
        const held = await gw.model.create({ "inputs": [input], "outputs": [top] });
        const create = () => ({ "optimizer": new gw.optimizers.SGD({ "learningRate": 0.01 }), "head": headOf(16), "compile": { "precision": "bfloat16" } });
        const { onGpu, onCpu } = await onBoth(held, {}, create, resource);
        const batches = [{ "x": [new gw.data.Tensor(numbers(32 * 8 * 8 * 16, 31), [32, 8, 8, 16])], "y": [new gw.data.Tensor(numbers(32 * 16, 32), [32, 16])] }];
        try {
            await fitOn(onGpu, batches);
            await fitOn(onCpu, batches);
            const { nodes } = onGpu.plan(resource);
            for (const op of ["conv2d", "matmul"]) {
                const matrices = matricesOf(backend, resource, op, "bfloat16");
                if (matrices !== null) {
                    check(nodes.some((node) => node.kernel === matrices && node.layer.startsWith("held/")), `${op} of the held layers on the matrix units: ${unitsOf(nodes).join("; ")}`);
                }
            }
            await trainedAlike(onGpu, onCpu, 1e-2, "beside the CPU");
        } finally {
            disposeBatches(batches);
            await Promise.all([onGpu.dispose(), onCpu.dispose(), held.dispose()]);
        }
    });
}, own);

// What a model holds: the memory the backend counts where it is made and freed (helpers/held-memory.js)
// on "webgpu", "vulkan" and "cuda", else the bytes the library asks for (gw.memory()). Two models
// over one held model of a wide layer, with it frozen and trainable, each predict and then train:
// what the training step holds beyond the prediction is less than the weights where the held model
// is frozen (the new layer's training, and at most a block of "vulkan"'s and "cuda"'s, 64 MiB, which
// the weights are larger than), and Adam's state of the weights at least where it trains.
add("a frozen held model's training step on a GPU holds no more than its prediction and the new layer's training; one that trains holds its gradients and the optimizer's state more", async (devices) => {
    const backend = backendOf(devices);
    const counter = ["webgpu", "vulkan", "cuda"].includes(backend) ? await countedMemory(backend) : null;
    const [rows, units] = backend === "vulkan" || backend === "cuda" ? [6144, 4096] : [1024, 1024];
    const weights = rows * units * 4;
    const input = new gw.layers.Input({ "shape": [rows] });
    const held = await gw.model.create({ "inputs": [input], "outputs": [new gw.layers.Dense({ "name": "wide", units, "useBias": false }).connect(input)] });
    try {
        await onNewResource(devices, async (resource) => {
            const bytes = () => (counter === null ? gw.memory().bytes[resource] ?? 0 : counter.held());
            const create = (trainable) => nestedModel(held, { trainable }, { "head": headOf(4), "optimizer": new gw.optimizers.Adam({ "learningRate": 1e-3 }), "resources": [resource] });
            const x = new gw.data.Tensor(new Float32Array(2 * rows).fill(0.5), [2, rows]);
            const batches = [{ "x": [x], "y": [new gw.data.Tensor(new Float32Array(8).fill(0.25), [2, 4])] }];
            const models = [];
            // The bytes that a new model of `trainable` holds after a prediction, and those its
            // training step holds beyond them.
            const measured = async (trainable) => {
                const model = await create(trainable);
                models.push(model);
                const start = bytes();
                await predictionsOf(model, [x]);
                const predicted = bytes();
                await fitOn(model, batches);
                return { "predicting": predicted - start, "training": bytes() - predicted };
            };
            try {
                const frozen = await measured(false);
                const trainable = await measured(true);
                const said = `the held model frozen: predicting ${frozen.predicting} bytes, training ${frozen.training} more; trainable: ${trainable.predicting}, ${trainable.training} more; the weights ${weights}`;
                check(frozen.training < weights, said);
                check(trainable.training >= 2 * weights, said);
            } finally {
                disposeBatches(batches);
                await Promise.all(models.map((model) => model.dispose()));
            }
        }, counter?.options ?? {});
    } finally {
        counter?.restore();
        await held.dispose();
    }
}, own);

add("an outer model in bfloat16 on a GPU keeps the casts of a frozen held model's weights over its training steps, and trains as without them kept", async (devices) => {
    await onNewResource(devices, async (resource) => {
        const held = await trainedModel("convolution");
        const create = (compile) => nestedModel(held, { "trainable": false }, { "head": headOf(3), "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }), "resources": [resource], "compile": { "precision": "bfloat16", ...compile } });
        const [kept, without] = [await create({}), await create({ "hoisting": false })];
        await sameHead(kept, without);
        const batches = await batchesOf(kept, "convolution", { "count": 4, "batch": 4 });
        // The values written while `model` trains on the batches: variables, and the values kept.
        const writtenBy = async (model) => {
            let count = 0;
            const stop = onRetired(() => count++);
            try {
                await fitOn(model, batches);
            } finally {
                stop();
            }
            return count;
        };
        try {
            await fitOn(kept, batches);
            await fitOn(without, batches);
            const [on, off] = [await writtenBy(kept), await writtenBy(without)];
            same(on, off, "the values written over four more training steps: the casts kept are not worked out again");
            const plan = kept.plan(resource);
            check(plan.kept.some((node) => node.layer.startsWith("held/")), `the work on the frozen weights kept: ${unitsOf(plan.kept).join("; ")}`);
            check(plan.keptMemory > 0, "the values kept are held after the training steps");
            same(without.plan(resource).kept.length, 0, "nothing kept with hoisting: false");
            await trainedAlike(kept, without, 1e-5, "beside the same model without its work kept");
        } finally {
            disposeBatches(batches);
            await Promise.all([kept.dispose(), without.dispose(), held.dispose()]);
        }
    });
}, own);
