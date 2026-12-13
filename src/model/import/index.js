// Model.importWeights() of a safetensors file: the options (importWeightsOptions()), and the copy of the
// file's tensors into a model's weights, in GradWeaver's layout (gradweaver.js) or converted from
// PyTorch's (pytorch.js), each by a conversion (convert.js). Everything is checked before the
// tensors are read: what is missing or left over (with `strict`), and every shape. Each weight is
// placed as soon as the tensors it is made of are read (groups.js).

import { formatShape, sameShape } from "../../core/graph/shape.js";
import { requireOptions } from "../../core/options.js";
import { keptValues, weightVariables } from "../weights.js";
import { gradweaverPlan } from "./gradweaver.js";
import { grouped } from "./groups.js";
import { pytorchPlan } from "./pytorch.js";

const LAYOUTS = ["gradweaver", "pytorch"];

/**
 * The options of importWeights(), checked: { strict, layout, names, format }; `layout` and `names`
 * are undefined where not given (they are for safetensors files alone), and `format` (checked by
 * ../formats.js) where the file's first bytes tell it.
 */
export function importWeightsOptions(options) {
    const { strict = true, layout, names, format } = requireOptions(options, ["strict", "layout", "names", "format"], "The options of importWeights()");
    if (typeof strict !== "boolean") {
        throw new TypeError("importWeights(): \"strict\" must be true or false.");
    }
    if (layout !== undefined && !LAYOUTS.includes(layout)) {
        throw new TypeError(`importWeights(): "layout" must be ${LAYOUTS.map((name) => `"${name}"`).join(" or ")}.`);
    }
    if (names !== undefined && (names === null || typeof names !== "object" || Array.isArray(names) || !Object.values(names).every((prefix) => typeof prefix === "string"))) {
        throw new TypeError("importWeights(): \"names\" must be an object that gives a layer's name the prefix of its keys in the file (\"\" for none).");
    }
    return { strict, layout, names, format };
}

// The names of a model's layers that hold weights: those `names` may name.
function layerNames(built, weights) {
    return new Set(built.layers?.map(({ prefix }) => prefix) ?? [...weights.keys()].map((name) => name.split("/")[0]));
}

/**
 * Copies the tensors of an open safetensors file (openSafetensors() of ../safetensors/) into a
 * model's weights: `built` is what model/build made of the model, `store` the store of its
 * variables, and `options` those of importWeightsOptions(). Gives the file up when anything fails.
 */
export async function importSafetensorsWeights(built, store, file, { strict, layout = "gradweaver", names = {} }) {
    try {
        const entries = new Map(file.entries.map((entry) => [entry.key, entry]));
        const has = (key) => entries.has(key);
        const weights = weightVariables(built);
        const known = layerNames(built, weights);
        const unknown = Object.keys(names).filter((name) => !known.has(name));
        if (unknown.length > 0) {
            throw new Error(`importWeights(): "names" names ${unknown.map((name) => `"${name}"`).join(", ")}, which this model has no layer of that holds weights.`);
        }
        if (layout === "pytorch" && built.layers === undefined) {
            throw new Error("importWeights(): PyTorch's layout is converted by layer type, which a loaded model does not know. Read the file with gw.data.readTensors() and set the weights with setWeights().");
        }
        const { conversions, reasons, consumed } = layout === "pytorch" ? pytorchPlan(built.layers, weights, has, names) : gradweaverPlan(weights, has, names, file.metadata);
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
        if (strict && (reasons.size > 0 || extra.length > 0)) {
            const missing = [...reasons].map(([name, reason]) => `${name} (${reason})`);
            const lists = [missing.length > 0 ? ` Not in the file: ${missing.join(", ")}.` : "", extra.length > 0 ? ` Not in this model: ${extra.join(", ")}.` : ""].join("");
            throw new Error(`importWeights(): the weights of the file and of this model differ.${lists} Pass { strict: false } to copy those that match.`);
        }
        for (const [name, { keys, expected }] of conversions) {
            const { shape } = weights.get(name);
            expected(shape).forEach((needed, index) => {
                const found = entries.get(keys[index]).shape;
                if (!sameShape(found, needed)) {
                    throw new RangeError(`importWeights(): variable "${name}" has shape ${formatShape(shape)} in this model, so "${keys[index]}" needs shape ${formatShape(needed)}${layout === "pytorch" ? " in PyTorch's layout" : ""}, but has ${formatShape(found)} in the file.`);
                }
            });
        }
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
