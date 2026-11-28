// Saving a model (Model.export()): the options of export(), and the entries and header of the
// model's file, which file/ writes. Every weight is saved in its own dtype; a checkpoint adds
// the masters, the optimizer's state and the training counters; quantizing (quantize.js) saves
// matrices and kernels as integer codes with scales.

import { castValues } from "../core/dtype/index.js";
import { notImplemented as notYet } from "../errors.js";
import { optimizerSettings } from "../optimizers/index.js";
import { VERSION } from "../version.js";
import { saveParts } from "./build/index.js";
import { requireObject } from "./checks.js";
import { writeModelFile } from "./file/index.js";
import { quantizableWeights, QUANTIZED_DTYPES, quantizedNames, quantizeGraph, quantizeValues } from "./quantize.js";

// The options of export(), checked: { optimizer, quantize }.
export function checkExportOptions(options) {
    const { format = "gradweaver", optimizer = false, quantize = null } = requireObject(options, "The options of export()");
    if (format === "pytorch") {
        throw notYet("Exporting to PyTorch");
    }
    if (format !== "gradweaver") {
        throw new TypeError("export(): \"format\" must be \"gradweaver\" or \"pytorch\".");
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
    return { optimizer, quantize };
}

/**
 * The chunks of a model's file (see Model.export()), an async generator:
 * - built:      what model/build made of the model
 * - store:      the store of its variables
 * - counters:   its training counters, { step, epoch }
 * - checkpoint: true to save the masters, the optimizer's state and the counters too
 * - quantize:   null, or the dtype that matrices and kernels are quantized to
 */
export function writeModel(built, store, counters, checkpoint, quantize) {
    let { graph, model } = saveParts(built);
    const quantized = quantize === null ? new Set() : quantizableWeights(graph);
    const current = (name) => (typeof store.hostData === "function" ? store.hostData(name) : store.get(name).data);
    const metricVariables = new Set(built.metricVariables);
    const saved = new Set(graph.variables.map(({ name }) => name));
    const entries = [];
    for (const name of saved) {
        const variable = built.graph.getVariable(name);
        if (quantized.has(name)) {
            // Computed when the codes are written, and kept for the scale that follows.
            let both = null;
            const parts = () => (both ??= (async () => quantizeValues(await current(name), variable.shape, variable.dtype, quantize))());
            const { codes, scale } = quantizedNames(name);
            entries.push(
                { "name": codes, "role": "weight", "dtype": quantize, "shape": variable.shape, "values": async () => (await parts()).codes },
                { "name": scale, "role": "weight", "dtype": variable.dtype, "shape": [variable.shape.at(-1)], "values": async () => (await parts()).scale }
            );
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
        ({ graph, model } = quantizeGraph({ graph, model }, quantized, quantize));
    }
    const header = {
        "library": "gradweaver",
        "version": VERSION,
        graph,
        model,
        "optimizer": built.optimizer ? optimizerSettings(built.optimizer) : null,
        ...(checkpoint ? { "training": { "step": counters.step, "epoch": counters.epoch } } : {})
    };
    return writeModelFile(header, entries);
}
