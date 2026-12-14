// Saving a model (Model.export()): the options of export(), what a saved model holds (the part
// of the graph that a file keeps, and the entries of its variables), and its files: the native
// file, whose header is made here and which file/ writes, or what pytorch/, onnx/export/ and
// keras/export/ write of the same (a PyTorch module, an ONNX graph, a Keras configuration). Every weight is saved in its own dtype; a checkpoint adds the masters, the
// optimizer's state and the training counters; quantizing (quantize.js) saves matrices and
// kernels as integer codes with scales, as a model file saves scaled weights, which a checkpoint
// saves by their masters.

import { castValues, isScaledWeight } from "../core/dtype/index.js";
import { requireOptions } from "../core/options.js";
import { optimizerSettings } from "../optimizers/index.js";
import { VERSION } from "../version.js";
import { saveParts } from "./build/index.js";
import { MODEL_FILE, writeModelFile } from "./file/index.js";
import { setExportNotes } from "./notes.js";
import { OPSETS, writeOnnx } from "./onnx/export/index.js";
import { writeKeras } from "./keras/export/index.js";
import { writeTfjs } from "./tfjs/export.js";
import { writePyTorch } from "./pytorch/index.js";
import { QUANTIZED_DTYPES, quantizedNames, quantizedWeights, quantizeGraph, quantizeValues } from "./quantize.js";

// The options each format of export() uses beside `format`: one it does not use is refused, so that
// a mistaken option does not pass unseen.
const FORMAT_OPTIONS = {
    "gradweaver": ["optimizer", "quantize"],
    "pytorch": ["quantize", "weights"],
    "onnx": ["opset", "quantize"],
    "keras": [],
    "tfjs": []
};

// The options of export(), checked: { format, optimizer, quantize, weights }.
function checkExportOptions(options) {
    const { format = "gradweaver", optimizer = false, quantize = null, weights = "safetensors", opset = OPSETS.default, average = false } = requireOptions(options, ["format", "optimizer", "quantize", "weights", "opset", "average"], "The options of export()");
    if (!Number.isInteger(opset) || opset < OPSETS.least || opset > OPSETS.most) {
        throw new TypeError(`export(): "opset" must be an ONNX opset from ${OPSETS.least} to ${OPSETS.most}.`);
    }
    if (weights !== "safetensors" && weights !== "pt") {
        throw new TypeError("export(): \"weights\" must be \"safetensors\" or \"pt\".");
    }
    const uses = FORMAT_OPTIONS[format];
    if (uses === undefined) {
        const names = Object.keys(FORMAT_OPTIONS).map((name) => `"${name}"`);
        throw new TypeError(`export(): "format" must be ${names.slice(0, -1).join(", ")} or ${names.at(-1)}.`);
    }
    if (format === "pytorch" && optimizer === true) {
        throw new TypeError("export(): a checkpoint (optimizer: true) is a GradWeaver file; PyTorch gets the model and its weights.");
    }
    if (typeof average !== "boolean" || (average && optimizer === true)) {
        throw new TypeError("export(): \"average\" must be true or false, and not true in a checkpoint (optimizer: true), which holds the weights and their averages both.");
    }
    const unused = Object.keys(options).filter((name) => name !== "format" && name !== "average" && options[name] !== undefined && !uses.includes(name));
    if (unused.length > 0) {
        throw new TypeError(`export(): ${unused.map((name) => `"${name}"`).join(" and ")} ${unused.length > 1 ? "are" : "is"} not an option of format "${format}", which takes ${uses.map((name) => `"${name}"`).join(" and ")}.`);
    }
    if (typeof optimizer !== "boolean") {
        throw new TypeError("export(): \"optimizer\" must be true or false.");
    }
    if (quantize !== null && !QUANTIZED_DTYPES.includes(quantize)) {
        throw new TypeError(`export(): "quantize" must be ${QUANTIZED_DTYPES.map((dtype) => `"${dtype}"`).join(" or ")}.`);
    }
    if (quantize !== null && optimizer) {
        throw new TypeError("export(): a checkpoint (optimizer: true) cannot be quantized: training resumes from the exact weights.");
    }
    return { format, optimizer, quantize, weights, opset, average };
}

/**
 * What a saved model holds: { graph, model, entries }, the part of the graph that a file keeps
 * and what its nodes are (saveParts()), and the variables, [{ name, role, dtype, shape, values }]
 * where values() resolves to the values in the typed array of `dtype`.
 * - built:      what model/build made of the model
 * - store:      the store of its variables
 * - checkpoint: true to save the masters and the optimizer's state too
 * - quantize:   null, or the dtype that matrices and kernels are quantized to
 */
function savedModel(built, store, checkpoint, quantize) {
    let { graph, model } = saveParts(built);
    // name -> the dtype of its codes: the weights quantize quantizes, and in a model file the
    // scaled weights, in their own dtype.
    const quantized = quantizedWeights(graph, quantize, checkpoint);
    const current = (name) => store.hostData(name);
    const metricVariables = new Set(built.metricVariables);
    const saved = new Set(graph.variables.map(({ name }) => name));
    const entries = [];
    for (const name of saved) {
        const variable = built.graph.getVariable(name);
        const dtype = quantized.get(name);
        if (dtype !== undefined) {
            // Computed when the codes are written, and kept for the scale that follows; then let
            // go, so that a model's codes are not all in memory until its last one is written.
            let both = null;
            const parts = () => (both ??= (async () => quantizeValues(await current(name), variable.shape, variable.masterDType, dtype))());
            const scales = async () => {
                const made = await parts();
                both = null;
                return made.scale;
            };
            const { codes, scale } = quantizedNames(name);
            entries.push(
                { "name": codes, "role": "weight", dtype, "shape": variable.shape, "values": async () => (await parts()).codes },
                { "name": scale, "role": "weight", "dtype": variable.masterDType, "shape": [variable.shape.at(-1)], "values": scales }
            );
        } else if (isScaledWeight(variable)) {
            // In a checkpoint: saved by its master alone (below), from which its codes follow.
        } else if (!metricVariables.has(name)) {
            // In its own dtype: a master is rounded, as every read in a layer rounds it.
            const values = async () => (variable.masterDType === variable.dtype ? current(name) : castValues(await current(name), variable.dtype));
            entries.push({ name, "role": "weight", "dtype": variable.dtype, "shape": variable.shape, values });
        }
    }
    if (checkpoint) {
        for (const name of saved) {
            const variable = built.graph.getVariable(name);
            if (variable.masterDType !== variable.dtype) {
                entries.push({ name, "role": "master", "dtype": variable.masterDType, "shape": variable.shape, "values": () => current(name) });
            }
        }
        // The optimizer's state: the variables it declared, which the file's graph does not hold.
        for (const variable of built.graph.variables.values()) {
            if (!saved.has(variable.name)) {
                entries.push({ "name": variable.name, "role": "optimizer", "dtype": variable.masterDType, "shape": variable.shape, "values": () => current(variable.name) });
            }
        }
    }
    if (quantized.size > 0) {
        ({ graph, model } = quantizeGraph({ graph, model }, quantized));
    }
    return { graph, model, entries };
}

/**
 * The chunks of a model's native file, an async generator, from the model (see savedModel()),
 * its training counters { step, epoch, rateScale } and the options.
 */
function writeModel(built, store, { step, epoch, rateScale }, checkpoint, quantize) {
    const { graph, model, entries } = savedModel(built, store, checkpoint, quantize);
    const header = {
        "library": "gradweaver",
        "version": VERSION,
        graph,
        model,
        "optimizer": built.optimizer ? optimizerSettings(built.optimizer) : null,
        // Of a model with phases: its optimizers, one per phase, or null where one cannot be saved.
        ...(built.parts.phases ? { "optimizers": built.optimizers ? optimizerSettings(built.optimizers) : null } : {}),
        ...(checkpoint ? { "training": { step, epoch, ...(rateScale === 1 ? {} : { rateScale }) } } : {})
    };
    return writeModelFile(header, entries);
}

/**
 * The files of a model as Model.export() saves them, an async generator of { file, chunk }: the
 * native file, or with format "pytorch" model.py and model.safetensors. `built` is what
 * model/build made of the model, `store` the store of its variables, `counters` its training
 * counters { step, epoch, rateScale }, and `options` those of export(), checked when the first chunk is
 * asked for.
 */
export async function* exportFiles(built, given, counters, options, averaged) {
    const { format, optimizer, quantize, weights, opset, average } = checkExportOptions(options);
    // With `average`: every weight written as its running average (averages.js).
    const store = average ? (await averaged())(given) : given;
    if (format === "pytorch") {
        yield* writePyTorch(savedModel(built, store, false, quantize), weights);
        return;
    }
    if (format === "keras" || format === "tfjs") {
        yield* (format === "keras" ? writeKeras : writeTfjs)(built, savedModel(built, store, false, null).entries);
        return;
    }
    if (format === "onnx") {
        const notes = [];
        yield* writeOnnx(savedModel(built, store, false, quantize), { opset, "given": options.opset !== undefined, notes });
        // What the export has to tell, in diagnostics(), in place of the last export's.
        setExportNotes(built, notes);
        return;
    }
    for await (const chunk of writeModel(built, store, counters, optimizer, quantize)) {
        yield { "file": MODEL_FILE, chunk };
    }
}

/**
 * Model.export(): gives `callback(chunk, file)` every chunk of the files exportFiles() writes, in
 * order, awaiting a callback that returns a Promise.
 */
export async function exportTo(callback, built, store, counters, options, averaged) {
    if (typeof callback !== "function") {
        throw new TypeError("export() needs a callback, which is given each chunk and the name of its file.");
    }
    for await (const { file, chunk } of exportFiles(built, store, counters, options, averaged)) {
        await callback(chunk, file);
    }
}
