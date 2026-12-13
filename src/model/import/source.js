// The layout "source", for importWeights() into a model imported from another tool's file (an ONNX
// file): each weight at the name it was imported from, laid out by the permutation recorded with
// it (the model's `sources`, decision 9 of the model formats plan), so that later weights of the
// same tool's file, or a `.pt` of the module the file was exported from, come in without a table
// of layer types, which such a model lacks.

import { permute } from "./convert.js";

/**
 * Where a model's weights are in a file, by their sources: `weights` are its weight variables by
 * name, `has(key)` whether the file has a key, `sources` variable -> { name, permutation }, and
 * `entries` key -> { dtype } of the file. Returns { conversions, reasons, consumed } as
 * gradweaverPlan() does; the file's tensors of no float dtype (shapes, counters such as
 * BatchNorm's num_batches_tracked) are no weights.
 */
export function sourcePlan(weights, has, sources, entries) {
    const conversions = new Map();
    const reasons = new Map();
    for (const name of weights.keys()) {
        const source = sources?.[name];
        if (source === undefined) {
            reasons.set(name, "it was not imported from another tool's file, so it has no source");
            continue;
        }
        if (!has(source.name)) {
            reasons.set(name, `the file has no ${source.name}`);
            continue;
        }
        const { permutation } = source;
        // Our axis j is the file's axis permutation[j].
        const fileShape = (shape) => shape.map((_, axis) => shape[permutation.indexOf(axis)]);
        conversions.set(name, {
            "keys": [source.name],
            "expected": (shape) => [fileShape(shape)],
            "values": ([tensor], shape) => ({ "values": permute(tensor.values, fileShape(shape), permutation), "dtype": tensor.dtype })
        });
    }
    const isFloat = (key) => ["float", "bfloat", "fp8"].some((kind) => String(entries.get(key)?.dtype).startsWith(kind));
    return { conversions, reasons, "consumed": (key) => !isFloat(key) };
}
