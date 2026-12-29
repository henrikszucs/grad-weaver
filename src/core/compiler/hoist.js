// Hoisting: the work of a step on its weights and constants alone, which the step does once and
// keeps until a weight it reads is written (docs/plans/done/2026-12-29-work-on-weights-kept.md). A
// program, built and rewritten but not yet placed, is split in two: the kept part, which assigns
// each value kept to a variable of its own, and the rest, which reads those as variables. The runs
// (core/runtime/executable/kept-work.js) work the kept part out again only after a write.
//
// An instruction is the kept part's where each of its inputs is a constant, a variable that the
// step does not assign, or a result of the kept part, and its result has no batch dimension. The
// values kept are those of the kept part that the rest reads, fetches or assigns, but not a view
// (a passthrough shares its input's memory: the rest takes it), and nothing of more bits than the
// largest variable or constant it is worked out from (a broadcast, a concatenation, int8 codes
// dequantized to float32, which would keep four times what quantization saved): such an
// instruction runs in the rest, from its inputs kept. A weight rounded to bfloat16 and widened
// again, as a layer of bfloat16 reads one for work in float32 (a batch normalization's), is kept:
// it is no larger than the weight. `dim` follows from shapes, and stays in the rest.

import { getDType } from "../dtype/index.js";
import { hasBatch } from "../graph/batch.js";
import { sizeOf } from "../graph/shape.js";
import { usedInstructions } from "./program/index.js";
import { attributeKey, formatNumber } from "./program/program-builder.js";

// Constants up to this many elements are named by their contents, larger ones by their array.
const NAMED_BY_CONTENTS = 16;

// Large constants' arrays -> a number of their own, by which kept values worked out from them are
// named: the steps of one graph read the same arrays, and two arrays are never taken for one.
const arrays = new WeakMap();
let arrayCount = 0;

const bitsOf = (value) => sizeOf(value.shape) * getDType(value.dtype).bits;

// True if an instruction's result can be a value kept: no view, and no more bits than the largest
// variable or constant it is worked out from (`largest`: a value's index -> those bits).
function keepable(instruction, values, largest) {
    return !instruction.passthrough && instruction.inputs.length > 0 && bitsOf(values[instruction.output]) <= largest.get(instruction.output);
}

// What a leaf is, as text: a variable by its name, a small constant by its contents, a large one by its array.
function leafText(value) {
    if (value.kind === "variable") {
        return `variable ${JSON.stringify(value.name)} ${value.dtype}`;
    }
    if (value.data.length <= NAMED_BY_CONTENTS) {
        return `constant ${value.dtype} [${value.shape.join(",")}] ${Array.from(value.data, formatNumber).join(",")}`;
    }
    if (!arrays.has(value.data)) {
        arrays.set(value.data, ++arrayCount);
    }
    return `constant ${value.dtype} [${value.shape.join(",")}] #${arrays.get(value.data)}`;
}

/**
 * The text that names a value of the kept part, and the variables it is worked out from:
 * { key, sources }. The key lists the work that gives the value, from the leaves, each line
 * naming its inputs by their place in the list, in the program's order: equal work in two
 * programs of one graph gets one key, and different work never does.
 */
function keyOf(index, values, producer) {
    const cone = [];
    const seen = new Set();
    const pending = [index];
    while (pending.length > 0) {
        const at = pending.pop();
        if (!seen.has(at)) {
            seen.add(at);
            cone.push(at);
            pending.push(...(producer.get(at)?.instruction.inputs ?? []));
        }
    }
    // Leaves first, then the work in the order the program computes it.
    const order = (at) => (producer.has(at) ? producer.get(at).position : -1);
    cone.sort((a, b) => order(a) - order(b) || a - b);
    const placeOf = new Map(cone.map((at, place) => [at, place]));
    const lines = cone.map((at) => {
        const instruction = producer.get(at);
        if (instruction === undefined) {
            return leafText(values[at]);
        }
        const { op, version, attrs, inputs } = instruction.instruction;
        return `${op}@${version} {${attributeKey(attrs)}} ${values[at].dtype} [${values[at].shape.join(",")}] (${inputs.map((input) => placeOf.get(input)).join(",")})`;
    });
    const sources = [...new Set(cone.filter((at) => values[at].kind === "variable").map((at) => values[at].name))].sort();
    return { "key": lines.join("\n"), sources };
}

/**
 * Splits a step's program into its kept part and the rest. Returns null where nothing is kept,
 * else { kept, rest, values }:
 * - kept:   the kept part, a program of its own values: its instructions, no fetches, and an
 *           assignment of each value kept to its variable
 * - rest:   the program, each value kept a variable leaf at its index: `kept: true`, held plain
 *           (`assigned`, as a variable that a step assigns is), `home` left for placement
 * - values: one per value kept, in the order of the program's values: { index, keptIndex, key,
 *           name, sources }, its index in `rest` and in `kept`, what names it (keyOf()), the name
 *           of its variable (`nameOf(key, value, sources)`, of its value { shape, dtype }), and the
 *           variables it is worked out from
 */
export function hoist(program, nameOf) {
    const { values, instructions, fetches, assigns } = program;
    const assigned = new Set(assigns.map(({ variable }) => variable));
    // Value index -> { instruction, position } of the instruction that computes it.
    const producer = new Map(instructions.map((instruction, position) => [instruction.output, { instruction, position }]));
    // The values that come from constants and from variables the step does not assign alone, and
    // the bits of the largest of those that each is worked out from.
    const fixed = new Set(values.flatMap((value, index) => (value.kind === "constant" || (value.kind === "variable" && !assigned.has(value.name)) ? [index] : [])));
    const largest = new Map([...fixed].map((index) => [index, bitsOf(values[index])]));
    for (const { op, inputs, output } of instructions) {
        if (op !== "dim" && !hasBatch(values[output].shape) && inputs.every((input) => fixed.has(input))) {
            fixed.add(output);
            largest.set(output, Math.max(...inputs.map((input) => largest.get(input))));
        }
    }
    // The rest's work, and what it reads: an instruction whose result the rest reads but which
    // cannot be kept runs in the rest too (and in the kept part, where a value kept needs it).
    const inRest = new Set(instructions.filter(({ output }) => !fixed.has(output)).map(({ output }) => output));
    let read;
    for (;;) {
        read = new Set([...fetches, ...assigns.map(({ value }) => value)]);
        instructions.filter(({ output }) => inRest.has(output)).forEach(({ inputs }) => inputs.forEach((input) => read.add(input)));
        const refused = [...read].filter((index) => producer.has(index) && !inRest.has(index) && !keepable(producer.get(index).instruction, values, largest));
        if (refused.length === 0) {
            break;
        }
        refused.forEach((index) => inRest.add(index));
    }
    const frontier = [...read].filter((index) => producer.has(index) && !inRest.has(index)).sort((a, b) => a - b);
    if (frontier.length === 0) {
        return null;
    }
    const kept = frontier.map((index) => {
        const { key, sources } = keyOf(index, values, producer);
        return { index, key, "name": nameOf(key, values[index], sources), sources };
    });

    // The kept part on values of its own: those its work reads and computes, in their order.
    const work = usedInstructions({ "fetches": [], "assigns": frontier.map((value) => ({ value })) }, instructions.filter(({ output }) => fixed.has(output)));
    const used = [...new Set(work.flatMap(({ inputs, output }) => [...inputs, output]))].sort((a, b) => a - b);
    const keptIndex = new Map(used.map((index, at) => [index, at]));
    const keptProgram = {
        "values": used.map((index) => values[index]),
        "instructions": work.map((instruction) => ({ ...instruction, "inputs": instruction.inputs.map((input) => keptIndex.get(input)), "output": keptIndex.get(instruction.output) })),
        "fetches": [],
        "assigns": kept.map(({ index, name }) => ({ "variable": name, "value": keptIndex.get(index) }))
    };

    const restValues = [...values];
    for (const { index, name } of kept) {
        const { shape, dtype } = values[index];
        restValues[index] = { "kind": "variable", name, shape, dtype, "trainable": false, "masterDType": dtype, "assigned": true, "kept": true };
    }
    const rest = { "values": restValues, "instructions": instructions.filter(({ output }) => inRest.has(output)), fetches, assigns };
    return { "kept": keptProgram, rest, "values": kept.map((value) => ({ ...value, "keptIndex": keptIndex.get(value.index) })) };
}
