// Models through files and precision plans, for the GPU cases of several backends: int8 and int4
// scaled weights trained by a plan, a plan of narrow floats applied, a checkpoint resumed, and
// weights in PyTorch's layout imported (as GPT-2's are), each on a GPU resource against the CPU.
// Free of Node.

import gw from "../../src/index.js";
import { writeSafetensors } from "../../src/model/safetensors/index.js";
import { agree, check, same } from "../cases/webgpu/checks.js";
import { arrayDataset, concatBytes, exportBytes, waveSamples } from "./models.js";

const L = gw.layers;

// The values of a tensor `model.predict()` gives for `probe`.
async function predicted(model, probe) {
    const output = await model.predict(probe);
    const values = Array.from(await output.data());
    output.dispose();
    return values;
}

// A model of 8 inputs and 2 outputs, two Dense layers ("hidden", "output") from seeds, on
// `resource`, trained by `optimizer` (Adam by default).
function denseModel(resource, optimizer = new gw.optimizers.Adam()) {
    const input = new L.Input({ "shape": [8] });
    const hidden = new L.Dense({ "name": "hidden", "units": 8, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 6 }) }).connect(input);
    const output = new L.Dense({ "name": "output", "units": 2, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 9 }) }).connect(hidden);
    return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], optimizer, "resources": [resource] });
}

/**
 * Checks that a precision plan of int8 and int4 kernels trains on a GPU resource as on the CPU
 * (`cpu`), within a few percent (a float32 difference can move a master across a halfway point
 * between two codes), and that the GPU's file predicts on the CPU what the model did on the GPU.
 * Resolves to the GPU model's plan, for the case to check where its nodes ran.
 */
export async function scaledTrainingAgrees(cpu, gpu) {
    const runs = [];
    const probe = new gw.data.Tensor(waveSamples(3).flatMap(({ x }) => x), [3, 8]);
    try {
        for (const resource of [cpu, gpu]) {
            const model = await denseModel(resource);
            const scaled = await gw.precision.apply(model, { "weights": { "hidden/kernel": "int8", "output/kernel": "int4" } }, { "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
            const dataset = arrayDataset(waveSamples(24), { "batch": 8 });
            try {
                const history = await scaled.fit(dataset, { "epochs": 3 });
                runs.push({
                    "losses": history.map((epoch) => epoch.losses.train[0]),
                    "master": (await scaled.evaluate(dataset, { "weights": "master" })).losses[0],
                    "predictions": await predicted(scaled, probe),
                    "file": await exportBytes(scaled),
                    "plan": scaled.plan()
                });
            } finally {
                dataset.dispose();
                await model.dispose();
                await scaled.dispose();
            }
        }
        const [onCpu, onGpu] = runs;
        agree(onGpu.losses, onCpu.losses, "float64", 5e-2, "losses");
        agree([onGpu.master], [onCpu.master], "float64", 5e-2, "master weights");
        const loaded = await gw.model.import(onGpu.file, { "resources": [cpu] });
        try {
            agree(await predicted(loaded, probe), onGpu.predictions, "float32", 1e-3, "the GPU's file on the CPU");
        } finally {
            await loaded.dispose();
        }
        return onGpu.plan;
    } finally {
        probe.dispose();
    }
}

/**
 * Checks that a precision plan of narrow floats (fp8 and float16 weights, bfloat16 outputs of a
 * layer), applied to a model trained on the CPU, predicts and evaluates on a GPU resource as on the
 * CPU (`cpu`): the GPU rounds as the host does; its sums differ within float32 precision, which can
 * move a bfloat16 output by a step.
 */
export async function appliedPlanAgrees(cpu, gpu) {
    const samples = waveSamples(32);
    const model = await denseModel(cpu);
    const probe = new gw.data.Tensor(samples.flatMap((sample) => sample.x), [32, 8]);
    try {
        await model.fit(arrayDataset(samples, { "batch": 8 }), { "epochs": 2 });
        const plan = { "weights": { "hidden/kernel": "fp8_e4m3", "output/kernel": "float16" }, "activations": { "hidden": "bfloat16" } };
        const resultsOn = async (resource) => {
            const applied = await gw.precision.apply(model, plan, { "resources": [resource] });
            try {
                return { "predictions": await predicted(applied, probe), "losses": (await applied.evaluate(arrayDataset(samples, { "batch": 8 }))).losses, "weights": gw.precision.planOf(applied).weights };
            } finally {
                await applied.dispose();
            }
        };
        const [here, there] = [await resultsOn(cpu), await resultsOn(gpu)];
        same(there.weights, here.weights, "the plan's weights");
        agree(there.predictions, here.predictions, "float32", 2e-2, "predictions");
        agree(there.losses, here.losses, "float32", 2e-2, "loss");
    } finally {
        probe.dispose();
        await model.dispose();
    }
}

/**
 * Checks that a model trained on a GPU resource saves a checkpoint (weights and the optimizer's
 * state read back from the GPU) that resumes there exactly, the epochs after it as the first run
 * had them; that its file predicts on the CPU (`cpu`) as on the GPU; and that its int8 export gives
 * the same codes on either. `optimizer()` makes the optimizer (Adam's by default).
 */
export async function checkpointResumes(cpu, gpu, optimizer = () => new gw.optimizers.Adam()) {
    const model = await denseModel(gpu, optimizer());
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(Array.from({ "length": 8 }, (_, j) => Math.sin(index + j)), [8]),
        "y": new gw.data.Tensor([Math.cos(index), index % 2], [2])
    }), { "batch": 8, "shuffle": true, "seed": 3 });
    dataset.add(...Array.from({ "length": 24 }, (_, index) => index));
    const probe = new gw.data.Tensor(Array.from({ "length": 16 }, (_, index) => Math.cos(index)), [2, 8]);
    const made = [];
    try {
        let checkpoint = null;
        const history = await model.fit(dataset, {
            "epochs": 4,
            "callbacks": {
                "onEpochEnd": async (epoch) => {
                    if (epoch === 1) {
                        checkpoint = await exportBytes(model, { "optimizer": true });
                    }
                }
            }
        });
        const resumed = await gw.model.import(checkpoint, { "resources": [gpu] });
        made.push(resumed);
        same(await resumed.fit(dataset, { "epochs": 2 }), history.slice(2), "the epochs after the checkpoint");
        const onCpu = await gw.model.import(await exportBytes(model), { "resources": [cpu] });
        made.push(onCpu);
        agree(await predicted(onCpu, probe), await predicted(model, probe), "float32", 1e-4, "predictions on the CPU");
        const quantized = await exportBytes(model, { "quantize": "int8" });
        const [quantizedOnGpu, quantizedOnCpu] = [await gw.model.import(quantized, { "resources": [gpu] }), await gw.model.import(quantized, { "resources": [cpu] })];
        made.push(quantizedOnGpu, quantizedOnCpu);
        agree(await predicted(quantizedOnGpu, probe), await predicted(quantizedOnCpu, probe), "float32", 1e-4, "quantized predictions");
    } finally {
        probe.dispose();
        dataset.dispose();
        for (const each of [model, ...made]) {
            await each.dispose();
        }
    }
}

// A model of a convolution, a GRU, attention, a normalization and a Dense layer on [4, 3]
// sequences, its layers named as PyTorch's modules would be.
function sequenceModel(resource) {
    const input = new L.Input({ "shape": [4, 3] });
    const conv = new L.Conv1D({ "filters": 2, "kernelSize": 2, "padding": "same", "name": "conv" }).connect(input);
    const gru = new L.GRU({ "units": 2, "returnSequences": true, "name": "gru" }).connect(conv);
    const attention = new L.MultiHeadAttention({ "heads": 1, "keyDim": 2, "name": "attention" }).connect(gru);
    const norm = new L.BatchNormalization({ "name": "norm" }).connect(attention);
    const output = new L.Dense({ "units": 1, "name": "linear" }).connect(norm);
    return gw.model.create({ "inputs": [input], "outputs": [output], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.SGD({ "learningRate": 0.05 }), "resources": [resource] });
}

// A matrix [rows, columns] of values (in rows) transposed.
const transposed = (values, rows, columns) => Array.from({ "length": values.length }, (_, index) => values[(index % rows) * columns + Math.floor(index / rows)]);

// The weights of sequenceModel() as PyTorch's modules hold them, in a safetensors file.
async function pytorchFile(ours) {
    const k = ours["conv/kernel"];
    const convWeight = Array.from({ "length": 12 }, (_, index) => {
        const [out, inside, tap] = [Math.floor(index / 6), Math.floor(index / 2) % 3, index % 2];
        return k[(tap * 3 + inside) * 2 + out];
    });
    // Our gates z, r, n as PyTorch's r, z, n: columns [r | z | n] of our matrices, as rows.
    const gates = (values, rows) => {
        const torch = transposed(values, rows, 6);
        return [...torch.slice(2 * rows, 4 * rows), ...torch.slice(0, 2 * rows), ...torch.slice(4 * rows)];
    };
    const gateBias = (values) => [...values.slice(2, 4), ...values.slice(0, 2), ...values.slice(4, 6)];
    const tensors = {
        "conv.weight": [[2, 3, 2], convWeight],
        "conv.bias": [[2], ours["conv/bias"]],
        "gru.weight_ih_l0": [[6, 2], gates(ours["gru/kernel"], 2)],
        "gru.weight_hh_l0": [[6, 2], gates(ours["gru/recurrentKernel"], 2)],
        "gru.bias_ih_l0": [[6], gateBias(ours["gru/bias"].slice(0, 6))],
        "gru.bias_hh_l0": [[6], gateBias(ours["gru/bias"].slice(6))],
        "attention.in_proj_weight": [[6, 2], ["query", "key", "value"].flatMap((name) => transposed(ours[`attention/${name}/kernel`], 2, 2))],
        "attention.in_proj_bias": [[6], ["query", "key", "value"].flatMap((name) => ours[`attention/${name}/bias`])],
        "attention.out_proj.weight": [[2, 2], transposed(ours["attention/output/kernel"], 2, 2)],
        "attention.out_proj.bias": [[2], ours["attention/output/bias"]],
        "norm.weight": [[2], ours["norm/gamma"]],
        "norm.bias": [[2], ours["norm/beta"]],
        "norm.running_mean": [[2], ours["norm/movingMean"]],
        "norm.running_var": [[2], ours["norm/movingVariance"]],
        "norm.num_batches_tracked": [[], [0]],
        "linear.weight": [[1, 2], transposed(ours["linear/kernel"], 2, 1)],
        "linear.bias": [[1], ours["linear/bias"]]
    };
    const chunks = [];
    const list = Object.entries(tensors).map(([key, [shape, values]]) => ({ key, "dtype": "float32", shape, "values": async () => Float32Array.from(values) }));
    for await (const chunk of writeSafetensors(list, {})) {
        chunks.push(chunk);
    }
    return concatBytes(chunks);
}

/**
 * Checks that weights in PyTorch's layout (`importWeights(file, { layout: "pytorch" })`, a
 * convolution's kernel transposed, a GRU's gates reordered, attention's projections cut) load into
 * a model on a GPU resource as into one on the CPU (`cpu`): the same weights, and predictions and
 * a training epoch after that agree within float32 precision.
 */
export async function pytorchImportAgrees(cpu, gpu) {
    const source = await sequenceModel(cpu);
    const tensors = await source.getWeights();
    const ours = {};
    for (const [name, tensor] of Object.entries(tensors)) {
        ours[name] = Array.from(await tensor.data());
        tensor.dispose();
    }
    await source.dispose();
    const file = await pytorchFile(ours);
    const samples = Array.from({ "length": 8 }, (_, index) => ({ "x": Array.from({ "length": 12 }, (__, k) => Math.sin(index * 0.7 + k)), "y": Array.from({ "length": 4 }, (__, k) => Math.cos(index + k)) }));
    const dataset = () => {
        const made = new gw.data.Dataset(async ({ x, y }) => ({ "x": new gw.data.Tensor(x, [4, 3]), "y": new gw.data.Tensor(y, [4, 1]) }), { "batch": 4 });
        made.add(...samples);
        return made;
    };
    const probe = new gw.data.Tensor(samples.flatMap((sample) => sample.x), [8, 4, 3]);
    const results = [];
    try {
        for (const resource of [cpu, gpu]) {
            const model = await sequenceModel(resource);
            try {
                await model.importWeights(file, { "layout": "pytorch" });
                const loaded = await model.getWeights();
                const weights = {};
                for (const [name, tensor] of Object.entries(loaded)) {
                    weights[name] = Array.from(await tensor.data());
                    tensor.dispose();
                }
                const before = await predicted(model, probe);
                const data = dataset();
                const losses = (await model.fit(data, { "epochs": 1 })).map((epoch) => epoch.losses.train[0]);
                data.dispose();
                results.push({ weights, before, losses, "after": await predicted(model, probe) });
            } finally {
                await model.dispose();
            }
        }
    } finally {
        probe.dispose();
    }
    const [onCpu, onGpu] = results;
    for (const [name, values] of Object.entries(ours)) {
        same(onGpu.weights[name], values, `${name} imported on the GPU`);
    }
    agree(onGpu.before, onCpu.before, "float32", 1e-4, "predictions after the import");
    agree(onGpu.losses, onCpu.losses, "float32", 1e-4, "the loss of an epoch");
    agree(onGpu.after, onCpu.after, "float32", 1e-4, "predictions after the epoch");
    check(onCpu.before.some((value, index) => value !== onCpu.after[index]), "the epoch changed the model");
}
