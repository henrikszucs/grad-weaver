// The zoo's fine-tuning (tests/zoo/fine-tuning.test.js; step 4 of
// docs/plans/done/2026-12-31-nested-models.md): MobileNetV3-Small's ImageNet network as PyTorch's
// exporter writes it to ONNX (python/fine_tuning.py), imported with gw.model.import() (channels
// last) and nested (gw.layers.Nested) cut at its pooled features (`outputs`), under a new Dense
// layer "head" of the weights of PyTorch's new nn.Linear, trained by fit() as PyTorch's side trains
// its network cut the same: frozen (the default export, `trainable: false`, its inference pass by
// default) and whole (the export that keeps its batch normalizations apart, `trainable: true`,
// `training: false`). Each run's losses, step by step, and each trained weight's change over it,
// against PyTorch's float64 by the yardstick (agreement.js); every other weight as it was, bit for
// bit; and where the network is frozen, no gradient of a convolution in the training step's plan.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import gw from "../../../src/index.js";
import { against, lossesAgainst, normDifference } from "./agreement.js";
import { inOurLayout } from "./layout.js";
import { runScript } from "./pytorch.js";

const SCRIPT = fileURLToPath(new URL("../python/fine_tuning.py", import.meta.url));
const REFERENCE = "float64-cpu";

/** The Nested layer's name: the network's weights are "backbone/<its own>" in the model. */
export const BACKBONE = "backbone";

/** The two runs: the network frozen, and the whole of it trained. */
export const MODES = ["frozen", "whole"];

// A safetensors file's tensors by key, { values (float64), shape }.
async function tensorsOf(bytes) {
    const { tensors } = await gw.data.readSafetensors(bytes);
    const read = new Map();
    for (const [key, tensor] of Object.entries(tensors)) {
        read.set(key, { "values": Float64Array.from(await tensor.data()), "shape": [...tensor.shape] });
        tensor.dispose();
    }
    return read;
}

/**
 * Runs the PyTorch side on `spec` (python/fine_tuning.py says what it holds) and `arrays`. Gives {
 * results, onnx: { folded, unfolded } (the files' bytes), head: key -> { values, shape } (the new
 * layer's starting weights), changes: run name -> mode -> key -> { values, shape } }.
 */
export async function fineTuningPyTorch(spec, arrays) {
    const read = runScript(SCRIPT, spec, arrays, (folder, results) => {
        const bytes = (file) => new Uint8Array(readFileSync(join(folder, file)));
        const files = results.runs.map((run) => [run.name, Object.fromEntries(MODES.map((mode) => [mode, bytes(run[mode].file)]))]);
        return { results, "onnx": { "folded": bytes("model.onnx"), "unfolded": bytes("model-unfolded.onnx") }, "head": bytes("head.safetensors"), files };
    });
    const changes = new Map();
    for (const [name, files] of read.files) {
        const modes = {};
        for (const mode of MODES) {
            modes[mode] = await tensorsOf(files[mode]);
        }
        changes.set(name, modes);
    }
    return { "results": read.results, "onnx": read.onnx, "head": await tensorsOf(read.head), changes };
}

// The layer of an imported network whose output is its pooled features, [batch, `features`]: the
// one so shaped (its name is the exporter's: "node_view", "node_Reshape_575").
function pooledOf(model, features) {
    const rows = model.summary().layers.filter(({ outputShapes }) => outputShapes.length === 1 && outputShapes[0].length === 2 && outputShapes[0][1] === features);
    if (rows.length !== 1) {
        throw new Error(`The imported network has ${rows.length} layers whose output is [batch, ${features}], not one: ${rows.map(({ name }) => name).join(", ")}`);
    }
    return rows[0].name;
}

// A dataset of samples `x` and `y` ({ values, shape }) in their order, in batches of `batch`.
function datasetOf(x, y, batch) {
    const at = ({ values, shape }, index, dtype) => {
        const size = values.length / shape[0];
        return new gw.data.Tensor(values.slice(index * size, (index + 1) * size), shape.slice(1), { dtype });
    };
    const dataset = new gw.data.Dataset(async (index) => ({ "x": at(x, index, "float32"), "y": at(y, index, "int32") }), { batch });
    dataset.add(...Array.from({ "length": x.shape[0] }, (_, index) => index));
    return dataset;
}

// The weights of `model` as they are trained (masters), float64 values by name.
async function weightsOf(model) {
    const weights = await model.getWeights({ "weights": "master" });
    const values = new Map();
    for (const [name, tensor] of Object.entries(weights)) {
        values.set(name, { "values": Float64Array.from(await tensor.data()), "shape": [...tensor.shape] });
        tensor.dispose();
    }
    return values;
}

/**
 * A run of `mode` on `resource` in `precision`: the mode's ONNX file (`pytorch.onnx`) imported on
 * the host, nested under a new layer of PyTorch's starting weights (`pytorch.head`) in a model on
 * the resource, trained by fit() on `run` ({ x, y } of { values, shape }) in batches of `batch`,
 * with SGD of `optimizer` (PyTorch's form). Gives { losses, before, after (our weights by name, {
 * values, shape }), plan (of its training step) }.
 */
export async function fineTunedOn(resource, pytorch, { run, batch, optimizer, mode, precision }) {
    const held = await gw.model.import(mode === "frozen" ? pytorch.onnx.folded : pytorch.onnx.unfolded, { "channels": "last" });
    let model = null;
    try {
        const head = pytorch.head.get("weight");
        const [units, features] = head.shape;
        const input = new gw.layers.Input({ "shape": run.x.shape.slice(1) });
        const options = mode === "frozen" ? { "trainable": false } : { "trainable": true, "training": false };
        const nested = new gw.layers.Nested({ "name": BACKBONE, "model": held, "outputs": [pooledOf(held, features)], ...options }).connect(input);
        const output = new gw.layers.Dense({ "name": "head", units }).connect(nested);
        model = await gw.model.create({
            "inputs": [input], "outputs": [output], "resources": [resource],
            "losses": [new gw.losses.SparseSoftmaxCrossEntropy()],
            "optimizer": new gw.optimizers.SGD({ ...optimizer, "form": "pytorch" }),
            "compile": precision === "float32" ? {} : { precision }
        });
        const starts = {
            "head/kernel": new gw.data.Tensor(Float32Array.from(inOurLayout(head, [features, units], "kernel")), [features, units]),
            "head/bias": new gw.data.Tensor(Float32Array.from(pytorch.head.get("bias").values), [units])
        };
        await model.setWeights(starts);
        Object.values(starts).forEach((tensor) => tensor.dispose());
        const before = await weightsOf(model);
        const losses = [];
        await model.fit(datasetOf(run.x, run.y, batch), { "epochs": 1, "callbacks": { "onBatchEnd": (_, logs) => void losses.push(logs.losses[0]) } });
        return { losses, before, "after": await weightsOf(model), "plan": model.plan(resource) };
    } finally {
        await model?.dispose();
        await held.dispose();
    }
}

// PyTorch's key of our weight `name`: the network's "backbone/features.0.1/weight" is
// "features.0.1.weight", the new layer's "head/kernel" and "head/bias" its "head.weight" and "head.bias".
function keyOf(name) {
    if (name.startsWith(`${BACKBONE}/`)) {
        const inner = name.slice(BACKBONE.length + 1);
        const at = inner.lastIndexOf("/");
        return `${inner.slice(0, at)}.${inner.slice(at + 1)}`;
    }
    return name === "head/kernel" ? "head.weight" : name.replace("/", ".");
}

// The ops of a convolution's gradients, of its kernel and of its input (a transposed convolution,
// which MobileNet has no layer of): what a training step that reaches into the network runs.
const CONVOLUTION_GRADIENT = /conv[23]dKernelGradient|conv[23]dTranspose/;

/**
 * The rows of a run of ours (`ours`, fineTunedOn()'s) of `mode` in `precision`, against PyTorch's
 * (fineTuningPyTorch()'s): the losses, step by step; each weight that PyTorch's run trains, its
 * change; every other weight of ours as it was; and where the network is frozen, no gradient of a
 * convolution in the training step.
 */
export function fineTuningRows(ours, pytorch, mode, precision) {
    const { runs } = pytorch.results;
    const reference = runs.find(({ name }) => name === REFERENCE);
    const yardsticks = runs.filter(({ name }) => name !== REFERENCE && name.startsWith(`${precision}-`));
    for (const run of [reference, ...yardsticks]) {
        // python/fine_tuning.py writes a loss that is not finite as null, which the envelope would
        // read as a distance of 1, passing every step after it.
        const step = run[mode].losses.indexOf(null);
        if (step !== -1) {
            throw new Error(`PyTorch's ${mode} run in ${run.name} diverged at step ${step + 1} (its loss is not finite): nothing to measure against at its rate`);
        }
    }
    const rows = lossesAgainst(`the ${mode} run's loss`, ours.losses, reference[mode].losses, yardsticks.map((run) => run[mode].losses));
    const changesOf = (run) => pytorch.changes.get(run.name)[mode];
    const trained = changesOf(reference);
    const unchanged = [];
    for (const [name, { values, shape }] of ours.before) {
        const key = keyOf(name);
        const after = ours.after.get(name).values;
        if (!trained.has(key)) {
            if (after.some((value, index) => !Object.is(value, values[index]))) {
                unchanged.push(name);
            }
            continue;
        }
        const ourChange = after.map((value, index) => value - values[index]);
        const theirs = (run) => inOurLayout(changesOf(run).get(key), shape, shape.length > 1 ? "kernel" : false);
        rows.push(against(`a weight's change in the ${mode} run, ${name}`, ourChange, theirs(reference), yardsticks.map(theirs), normDifference));
    }
    const missing = [...trained.keys()].filter((key) => ![...ours.before.keys()].some((name) => keyOf(name) === key));
    const counted = (what, names) => ({ "what": names.length === 0 ? what : `${what} (${names.slice(0, 4).join(", ")}${names.length > 4 ? ", ..." : ""})`, "ours": names.length, "pytorch": 0, "noise": false, "passes": names.length === 0 });
    rows.push(counted(`the ${mode} run: PyTorch's trained tensors that we do not hold`, missing));
    rows.push(counted(`the ${mode} run: weights that PyTorch's does not train, changed`, unchanged));
    if (mode === "frozen") {
        const gradients = ours.plan.nodes.filter(({ op }) => CONVOLUTION_GRADIENT.test(op));
        rows.push(counted("the frozen run's training step: units of a convolution's gradient", gradients.map(({ op, kernel }) => `${op} ${kernel}`)));
    }
    return rows;
}
