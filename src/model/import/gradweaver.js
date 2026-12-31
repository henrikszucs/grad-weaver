// GradWeaver's layout, for importWeights() of a safetensors file (index.js): each weight as this
// library and Keras shape it, at its name with "." for "/" ("dense_1/kernel" at
// "dense_1.kernel"), or at that name made of Python identifiers, as the PyTorch export writes it
// (identifierOf() in ../pytorch/names.js). A quantized export's codes and scale give the weight
// they stand for.

import { identifierOf } from "../pytorch/names.js";
import { quantizedNames } from "../quantize.js";
import { as, at, dequantized, namedHead } from "./convert.js";

// The keys a variable may be at, in the order they are looked for: its layer at the prefix `names`
// gives for it, or for a Nested layer that holds it (namedHead()), or at its own name (the first
// part of its name).
function keysOf(name, names) {
    const { head, rest } = namedHead(name, names, name.split("/").length - 1);
    const [heads, parts] = head !== null ? [[head], rest] : [[rest[0], identifierOf(rest[0])], rest.slice(1)];
    const tails = [parts.join("."), parts.map(identifierOf).join(".")];
    return [...new Set(heads.flatMap((each) => tails.map((tail) => at(each, tail))))];
}

/**
 * Where a model's weights are in a file of GradWeaver's layout: `weights` are its weight
 * variables by name, `has(key)` whether the file has a key, `names` layer name -> prefix, and
 * `metadata` the file's. Returns { conversions, reasons, consumed } as pytorchPlan() does. Two
 * weights at one key are an error.
 */
export function gradweaverPlan(weights, has, names, metadata) {
    const conversions = new Map();
    const reasons = new Map();
    const owners = new Map();
    for (const name of weights.keys()) {
        const keys = keysOf(name, names);
        const key = keys.find(has);
        const { codes, scale } = quantizedNames(name);
        const pair = [keysOf(codes, names).find(has), keysOf(scale, names).find(has)];
        const found = key !== undefined ? as(key) : pair.every((part) => part !== undefined) ? dequantized(...pair) : null;
        if (found === null) {
            reasons.set(name, `the file has no ${keys[0]}`);
            continue;
        }
        for (const taken of found.keys) {
            if (owners.has(taken)) {
                throw new Error(`importWeights(): weights "${owners.get(taken)}" and "${name}" of this model are both at "${taken}" of the file. Say where their layers are with { names }.`);
            }
            owners.set(taken, name);
        }
        conversions.set(name, found);
    }
    // The constants of a module that GradWeaver exported, which are no weights.
    const exported = typeof metadata.producer === "string" && metadata.producer.startsWith("GradWeaver");
    return { conversions, reasons, "consumed": exported ? (key) => key.startsWith("constants.") : () => false };
}
