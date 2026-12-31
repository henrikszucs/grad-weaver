// Model.importWeights() of a safetensors file: the options (importWeightsOptions()), and the copy of the
// file's tensors into a model's weights, in GradWeaver's layout (gradweaver.js), converted from
// PyTorch's (pytorch.js), or by the sources of an imported model (source.js), each by a
// conversion (convert.js). Everything is checked before the
// tensors are read: what is missing or left over (with `strict`), and every shape. Each weight is
// placed as soon as the tensors it is made of are read (groups.js).

import { formatShape, sameShape } from "../../core/graph/shape.js";
import { requireOptions } from "../../core/options.js";
import { keptValues, weightVariables } from "../weights.js";
import { gradweaverPlan } from "./gradweaver.js";
import { grouped } from "./groups.js";
import { pytorchPlan } from "./pytorch.js";
import { sourcePlan } from "./source.js";

const LAYOUTS = ["gradweaver", "pytorch", "source", "keras"];

/**
 * The options of importWeights(), checked: { strict, layout, names, format, key, files, conv1d };
 * `layout` and `names` are undefined where not given (they are for safetensors and PyTorch files),
 * `conv1d` false (it is for PyTorch's layout), `format`
 * (checked by ../formats.js) where the file's first bytes tell it, and `key` (a PyTorch
 * checkpoint's state dict, ../torch-file/) where the file holds one.
 */
export function importWeightsOptions(options) {
    const { strict = true, layout, names, format, key, files, conv1d = false } = requireOptions(options, ["strict", "layout", "names", "format", "key", "files", "conv1d"], "The options of importWeights()");
    if (files !== undefined && typeof files !== "function") {
        throw new TypeError("importWeights(): \"files\" must be a function of a shard's name that gives its source.");
    }
    if (key !== undefined && typeof key !== "string") {
        throw new TypeError("importWeights(): \"key\" must be a string: the keys of the dicts on the way to a checkpoint's state dict, joined by \".\".");
    }
    if (typeof strict !== "boolean") {
        throw new TypeError("importWeights(): \"strict\" must be true or false.");
    }
    if (layout !== undefined && !LAYOUTS.includes(layout)) {
        throw new TypeError("importWeights(): \"layout\" must be \"gradweaver\", \"pytorch\", \"source\" or \"keras\".");
    }
    if (names !== undefined && (names === null || typeof names !== "object" || Array.isArray(names) || !Object.values(names).every((prefix) => typeof prefix === "string"))) {
        throw new TypeError("importWeights(): \"names\" must be an object that gives a layer's name the prefix of its keys in the file (\"\" for none).");
    }
    if (conv1d !== false && conv1d !== true && !(Array.isArray(conv1d) && conv1d.every((name) => typeof name === "string"))) {
        throw new TypeError("importWeights(): \"conv1d\" must be true, false or a list of the names of Dense layers whose modules are GPT-2's Conv1D.");
    }
    if (conv1d !== false && layout !== "pytorch") {
        throw new TypeError("importWeights(): \"conv1d\" names the Dense layers that read GPT-2's Conv1D modules, which PyTorch's layout converts: give it with { layout: \"pytorch\" }.");
    }
    return { strict, layout, names, format, key, files, conv1d };
}

// The names of a model's layers that hold weights: those `names` may name, with the Nested layers
// that hold them (each leading part of a prefix made under one, "backbone/dense_1").
function layerNames(built, weights) {
    const prefixes = built.layers?.map(({ prefix }) => prefix) ?? [...weights.keys()].map((name) => name.split("/").slice(0, -1).join("/"));
    return new Set(prefixes.flatMap((prefix) => prefix.split("/").map((_, index, parts) => parts.slice(0, index + 1).join("/"))));
}

// How a layout's plan fits a file: { conversions, reasons, extra, mismatch }, `reasons` the weights
// missing (name -> why), `extra` the keys no weight uses, `mismatch` the first shape that does not
// fit, as a message, or null.
function fitOf(built, weights, file, layout, names, conv1d = false) {
    const entries = new Map(file.entries.map((entry) => [entry.key, entry]));
    const has = (key) => entries.has(key);
    const { conversions, reasons, consumed } = layout === "pytorch" ? pytorchPlan(built.layers, weights, has, names, conv1d)
        : layout === "source" ? sourcePlan(weights, has, built.parts.sources, entries) : gradweaverPlan(weights, has, names, file.metadata);
    // A conversion whose keys the file lacks leaves its weight missing.
    for (const [name, conversion] of conversions) {
        const absent = conversion.keys.filter((key) => !has(key));
        if (absent.length > 0) {
            conversions.delete(name);
            reasons.set(name, `the file has no ${absent.join(", ")}`);
        }
    }
    const used = new Set([...conversions.values()].flatMap(({ keys }) => keys));
    const extra = [...entries.keys()].filter((key) => !used.has(key) && !consumed(key));
    let mismatch = null;
    for (const [name, { keys, expected, fits = sameShape, needs = formatShape }] of conversions) {
        const { shape } = weights.get(name);
        expected(shape).forEach((needed, index) => {
            const found = entries.get(keys[index]).shape;
            if (mismatch === null && !fits(found, needed)) {
                mismatch = `importWeights(): variable "${name}" has shape ${formatShape(shape)} in this model, so "${keys[index]}" needs shape ${needs(needed)}${layout === "pytorch" ? " in PyTorch's layout" : ""}, but has ${formatShape(found)} in the file.`;
            }
        });
    }
    return { conversions, reasons, extra, mismatch, used };
}

/**
 * Copies the tensors of an open file of tensors (openSafetensors() of ../safetensors/, or
 * openTorchFile() of ../torch-file/) into a model's weights: `built` is what model/build made of
 * the model, `store` the store of its variables, and `options` those of importWeightsOptions().
 * Gives the file up when anything fails. Where a PyTorch file does not fit GradWeaver's layout (the
 * default) but fits PyTorch's, the error says so.
 */
export async function importSafetensorsWeights(built, store, file, { strict, layout, names = {}, conv1d = false }) {
    try {
        const weights = weightVariables(built);
        const known = layerNames(built, weights);
        const unknown = Object.keys(names).filter((name) => !known.has(name));
        if (unknown.length > 0) {
            throw new Error(`importWeights(): "names" names ${unknown.map((name) => `"${name}"`).join(", ")}, which this model has no layer of that holds weights.`);
        }
        if (layout === "source" && !built.parts.sources) {
            throw new Error("importWeights(): the layout \"source\" follows the weights of a model imported from another tool's file (ONNX) back to their names there, and this model was not.");
        }
        if (layout === "pytorch" && built.layers === undefined) {
            throw new Error("importWeights(): PyTorch's layout is converted by layer type, which a loaded model does not know. Read the file with gw.data.readTensors() and set the weights with setWeights().");
        }
        const chosen = layout ?? "gradweaver";
        const fit = fitOf(built, weights, file, chosen, names, conv1d);
        const fails = (each) => (strict && (each.reasons.size > 0 || each.extra.length > 0)) || each.mismatch !== null;
        // A PyTorch file read in GradWeaver's layout that fits PyTorch's: a hint, in the error.
        const hint = () => (layout === undefined && file.format === "pytorch" && built.layers !== undefined && !fails(fitOf(built, weights, file, "pytorch", names))
            ? " The file fits PyTorch's layout: pass { layout: \"pytorch\" } to convert it from a torch.nn module's state_dict."
            : "");
        if (strict && (fit.reasons.size > 0 || fit.extra.length > 0)) {
            const missing = [...fit.reasons].map(([name, reason]) => `${name} (${reason})`);
            const lists = [missing.length > 0 ? ` Not in the file: ${missing.join(", ")}.` : "", fit.extra.length > 0 ? ` Not in this model: ${fit.extra.join(", ")}.` : ""].join("");
            throw new Error(`importWeights(): the weights of the file and of this model differ.${lists} Pass { strict: false } to copy those that match.${hint()}`);
        }
        if (fit.mismatch !== null) {
            throw new RangeError(`${fit.mismatch}${hint()}`);
        }
        const { conversions, used } = fit;
        const groups = new Map([...conversions].map(([name, { keys }]) => [name, keys]));
        await file.read((key) => used.has(key), grouped(groups, (name, tensors) => {
            const variable = weights.get(name);
            const { values, dtype } = conversions.get(name).values(tensors, variable.shape);
            store.place(name, keptValues(values, dtype, variable.masterDType));
        }));
    } catch (error) {
        file.close();
        throw error;
    }
}
