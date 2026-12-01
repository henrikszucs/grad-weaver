// Quantizing a trained model's weights for a smaller file (Model.export with { quantize }), as
// "Scaled quantization" in docs/plans/2026-11-27-core-architecture.md describes: symmetric, with
// one scale per channel of the last axis (a Dense layer's units, a Conv2D layer's filters), and
// int8 or int4 codes. In the saved graph, every read of such a weight becomes a dequantize of its
// codes and scale, so a loaded model calculates with the values the codes stand for.

import { getDType } from "../core/dtype/index.js";
import { sizeOf } from "../core/graph/shape.js";
import { getReferenceKernel } from "../ops/reference/index.js";
import { getOp } from "../ops/registry.js";

export const QUANTIZED_DTYPES = ["int8", "int4"];

// The names of the two variables that replace a weight.
export function quantizedNames(name) {
    return { "codes": `${name}/codes`, "scale": `${name}/scale` };
}

/**
 * The weights of a saved graph (see saveParts() in model/build/saved.js) that quantizing replaces:
 * trainable variables of a native float dtype without masters, with two dimensions or more,
 * which nothing in the graph assigns, and whose replacements' names are free. Biases,
 * normalization parameters and narrow weights stay as they are.
 */
export function quantizableWeights(data) {
    const taken = new Set(data.variables.map(({ name }) => name));
    const assigned = new Set(data.nodes.filter((node) => node.op === "assign").map((node) => node.attrs.variable));
    return new Set(data.variables
        .filter(({ name, shape, dtype, masterDType, trainable }) => trainable && shape.length >= 2 && dtype === masterDType
            && getDType(dtype).kind === "float" && !getDType(dtype).packed && !assigned.has(name)
            && !Object.values(quantizedNames(name)).some((replacement) => taken.has(replacement)))
        .map(({ name }) => name));
}

/**
 * The saved graph and model description with the `weights` (names) quantized to `dtype`: each
 * weight becomes two variables that are not trained, its codes (its shape, in `dtype`) and its
 * scale (one per channel of the last axis, in the weight's dtype), and each read of it becomes
 * reads of the two and a dequantize, in the read's scope. Node positions in the description are
 * moved along.
 */
export function quantizeGraph({ graph: data, model }, weights, dtype) {
    const variables = data.variables.flatMap((variable) => {
        if (!weights.has(variable.name)) {
            return [variable];
        }
        const { codes, scale } = quantizedNames(variable.name);
        return [
            { "name": codes, "shape": [...variable.shape], dtype, "masterDType": dtype, "trainable": false },
            { "name": scale, "shape": [variable.shape.at(-1)], "dtype": variable.dtype, "masterDType": variable.dtype, "trainable": false }
        ];
    });
    const nodes = [];
    // old position -> new position
    const moved = [];
    for (const [index, node] of data.nodes.entries()) {
        if (node.op === "read" && weights.has(node.attrs.variable)) {
            const { codes, scale } = quantizedNames(node.attrs.variable);
            const first = nodes.length;
            nodes.push(
                { ...node, "attrs": { ...node.attrs, "variable": codes } },
                { ...node, "attrs": { ...node.attrs, "variable": scale } },
                { "op": "dequantize", "version": getOp("dequantize").version, "inputs": [[first, 0], [first + 1, 0]], "attrs": {}, "scope": node.scope }
            );
        } else {
            nodes.push({ ...node, "inputs": node.inputs.map(([source, output]) => [moved[source], output]) });
        }
        moved[index] = nodes.length - 1;
    }
    const value = ([index, output]) => [moved[index], output];
    const position = (index) => moved[index];
    const perPass = (refs, move) => Object.fromEntries(Object.entries(refs).map(([pass, list]) => [pass, list?.map(move) ?? null]));
    return {
        "graph": { ...data, variables, nodes },
        "model": {
            ...model,
            "outputs": perPass(model.outputs, value),
            "extraLosses": model.extraLosses.map(value),
            "trainingAssigns": model.trainingAssigns.map(position),
            "losses": model.losses.map((loss) => Object.fromEntries(Object.entries(loss).map(([key, ref]) => [key, Array.isArray(ref) ? value(ref) : ref]))),
            "metrics": { ...model.metrics, "updates": perPass(model.metrics.updates, position), "results": model.metrics.results.map(value) }
        }
    };
}

/**
 * The codes and scales of a weight's values (in the typed array of `weightDType`): per channel
 * of the last axis, the scale is the largest magnitude over the largest code (127 for int8, 7
 * for int4), stored in the weight's dtype, or 1 for a channel of zeros; the codes are what the
 * quantize op gives (rounded half to even, saturated). NaN is left out of the largest magnitude
 * and gives the code 0.
 */
export function quantizeValues(values, shape, weightDType, dtype) {
    const channels = shape.at(-1);
    const largest = 2 ** (getDType(dtype).bits - 1) - 1;
    const magnitudes = new Float64Array(channels);
    for (let i = 0; i < values.length; i++) {
        const magnitude = Math.abs(values[i]);
        if (magnitude > magnitudes[i % channels]) {
            magnitudes[i % channels] = magnitude;
        }
    }
    const scale = new (getDType(weightDType).array)(channels);
    magnitudes.forEach((magnitude, channel) => {
        scale[channel] = magnitude / largest;
        if (!(scale[channel] > 0) || !Number.isFinite(scale[channel])) {
            scale[channel] = 1;
        }
    });
    const codes = getReferenceKernel("quantize")([
        { "data": values, shape, "dtype": weightDType },
        { "data": scale, "shape": [channels], "dtype": weightDType }
    ], { dtype }, { shape, dtype, "data": new (getDType(dtype).array)(sizeOf(shape)) });
    return { codes, scale };
}
