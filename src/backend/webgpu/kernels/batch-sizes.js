// Shaders that serve every batch size (helpers.js). A kernel's shaders are built for the batch
// size of its plan, with their sizes in the source, so each new batch size (an epoch's last batch,
// predict() of another number of samples) made new sources, which the device compiled again: on
// a desktop GPU, a tenth of a second to more than a second, where a step took a few milliseconds.
// In a plan for any batch size, one other than its step's first (PreparedPlans), shaders are also
// built for a few other batch sizes, and where a source differs from those only in numbers,
// the numbers that differ are read from a buffer of parameters, which the plan writes with its
// batch size's: the source is then the same for every batch size whose shader has the same
// structure, and compiles once. A source that differs otherwise (a product tiled differently, a
// dimension of 1), or in a number WGSL needs as a constant, stays as built. Either way the source
// is the key of its pipeline, with every number left in it, so no plan runs another's numbers.
// Which numbers differ depends on the probes, so the device remembers them for each structure of
// source (its text without its numbers), and every batch size reads all of those from parameters:
// after a size or two, the sizes of a structure share its source. The step's first batch size
// keeps shaders of its own, whose numbers the compiler folds: read from parameters, they made a
// step of shakespeare 14% slower.

import { batchFactor, isBatch } from "../../../core/graph/batch.js";
import { resolveShape } from "../../../core/graph/shape.js";

// The other batch sizes the shaders are built for: a step down and up (one of which a shader at
// the edge of a choice, a product's tiling, still matches), and two jumps, so that numbers that
// follow the batch size in steps (workgroups, tiles) differ too. Not 1, whose shapes of 1 change
// the structure of many shaders.
const probesOf = (batch) => [batch - 1, batch + 1, 2 * batch + 3, 4 * batch + 9].filter((size) => size > 1);

// A number in WGSL: hexadecimal, a float, or an integer, with its suffix; not one in a name. In a
// group, so that split() keeps the numbers: a source splits into text, number, text, ...
const NUMBERS = /(?<![\w.])(0x[0-9a-fA-F]+[iu]?|\d+\.\d*(?:e[+-]?\d+)?f?|\d+e[+-]?\d+f?|\d+[iu]?)(?![\w.])/;
// Lines whose numbers WGSL needs as constants: attributes, types and constant declarations.
const CONSTANT_LINE = /@|\b(const|override)\b|var<workgroup>|array</;

// Device -> structure of source -> the positions of its numbers that have differed: of the
// structures met most recently, as many as the device keeps pipelines (its pipelineLimit), the one
// met longest ago first. A structure let go of is learnt again, at the cost of a compile or two.
const differing = new WeakMap();
const STRUCTURE_LIMIT = 512;

// The batch size of shapes, from their symbolic forms (value shapes, with BATCH), or undefined.
export function batchOf(pairs) {
    for (const [symbolic, shape] of pairs) {
        const at = symbolic?.findIndex(isBatch) ?? -1;
        if (at >= 0 && shape !== null && shape !== undefined) {
            return shape[at] / batchFactor(symbolic[at]);
        }
    }
    return undefined;
}

// A kernel's node at another batch size: the shapes of its inputs and output from their
// symbolic forms, which the plan gives them (unitNode() in core/runtime/executable/units.js).
export function nodeAt(node, batch) {
    const at = (value) => (value.symbolic ? { ...value, "shape": resolveShape(value.symbolic, batch) } : value);
    return { ...node, "inputs": node.inputs.map(at), "output": at(node.output) };
}

// The shapes of the values `indices` of a program at a batch size, by value: `shapesAt(batch)`.
export const shapesAtBatch = (indices, values) => (batch) => {
    const at = [];
    indices.forEach((index) => {
        at[index] = resolveShape(values[index].shape, batch);
    });
    return at;
};

// The batch size of a kernel's node, or undefined.
export const batchOfNode = (node) => batchOf([...node.inputs, node.output].map((value) => [value.symbolic, value.shape]));

/**
 * Builds a kernel's passes for its batch size and the probes, on a device: `build(batch)` returns
 * { passes, scratch, constants } (passesKernel()), for the node's batch size when given none.
 * Returns the passes as built, each with `general` (generalize()) where its source can serve
 * other batch sizes, else null.
 */
export function generalPasses(device, batch, build) {
    const built = build(undefined);
    if (batch === undefined) {
        return built.passes.map((pass) => ({ ...pass, "general": null }));
    }
    const probes = [];
    for (const size of probesOf(batch)) {
        try {
            const probe = build(size);
            if (probe.passes.length === built.passes.length && probe.passes.every((pass, k) => sameBindings(pass, built.passes[k]))) {
                probes.push(probe);
            }
        } catch {
            // A size the kernel cannot take (a limit of the device): not a probe.
        }
    }
    if (!differing.has(device)) {
        differing.set(device, new Map());
    }
    const seen = differing.get(device);
    const passes = built.passes.map((pass, k) => ({ ...pass, "general": generalize(pass.source, probes.map((probe) => probe.passes[k].source), seen) }));
    while (seen.size > (device.pipelineLimit ?? STRUCTURE_LIMIT)) {
        seen.delete(seen.keys().next().value);
    }
    return passes;
}

const sameBindings = (a, b) => String(a.inputs) === String(b.inputs) && (a.result ?? true) === (b.result ?? true);

/**
 * The source `source` with its numbers that differ in some of `others` (the same shader for other
 * batch sizes), or that differed before in a source of its structure (`seen`, which it adds to),
 * read from `parameters`: { text(binding, offset), values }, text() the source with the
 * parameters declared at a binding and its own from `offset` on, values their bits; or null where
 * no number differs, or one that differs must stay constant.
 */
function generalize(source, others, seen) {
    const parts = source.split(NUMBERS);
    const structure = parts.filter((_, k) => k % 2 === 0).join("#");
    const positions = new Set(seen.get(structure));
    for (const other of others.map((text) => text.split(NUMBERS))) {
        if (other.length === parts.length && other.every((part, k) => k % 2 === 1 || part === parts[k])) {
            other.forEach((part, k) => k % 2 === 1 && part !== parts[k] && positions.add(k));
        }
    }
    if (positions.size === 0) {
        return null;
    }
    const pieces = [...parts];
    const values = [];
    // Where each part starts in the source: a number's line is the source's, whole, also where
    // other numbers stand before it on the line.
    const starts = [];
    parts.reduce((start, part, k) => (starts[k] = start) + part.length, 0);
    for (const k of [...positions].sort((a, b) => a - b)) {
        const end = source.indexOf("\n", starts[k]);
        const line = source.slice(source.lastIndexOf("\n", starts[k]) + 1, end < 0 ? source.length : end);
        const parameter = parameterOf(parts[k], source);
        if (parameter === null || CONSTANT_LINE.test(line)) {
            return null;
        }
        // A mark for the parameter's index, which text() makes the index in the kernel's.
        pieces[k] = parameter.read(`parameters[\u0000${values.length}\u0000]`);
        values.push(parameter.bits);
    }
    // Met last: at the end of the Map's order.
    seen.delete(structure);
    seen.set(structure, positions);
    const text = pieces.join("");
    return {
        "text": (binding, offset) => {
            // After the directives (enable f16;), which come first.
            const lines = text.replace(/\u0000(\d+)\u0000/g, (_, index) => String(offset + Number(index))).split("\n");
            const at = lines.findIndex((line) => !line.startsWith("enable ") && line !== "");
            lines.splice(at, 0, `@group(0) @binding(${binding}) var<storage, read> parameters: array<u32>;`);
            return lines.join("\n");
        },
        "values": Uint32Array.from(values)
    };
}

// A number of WGSL as a parameter: its 32 bits, and the expression that reads it back; or null for
// one whose type follows from where it is (an integer without suffix, a float in a shader of f16).
function parameterOf(literal, source) {
    if (literal.endsWith("u")) {
        return { "bits": Number(literal.slice(0, -1)) >>> 0, "read": (at) => at };
    }
    if (literal.endsWith("i")) {
        return { "bits": Number(literal.slice(0, -1)) >>> 0, "read": (at) => `bitcast<i32>(${at})` };
    }
    if (/[.e]/.test(literal) && !literal.startsWith("0x") && !source.includes("enable f16")) {
        const bits = new Uint32Array(new Float32Array([Number(literal.replace(/f$/, ""))]).buffer)[0];
        return { bits, "read": (at) => `bitcast<f32>(${at})` };
    }
    return null;
}
