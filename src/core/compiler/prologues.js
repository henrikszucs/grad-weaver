// Reductions that read through the element-wise work before them (prologues), on a device whose
// generator can do it (its canStart(); "vulkan" and "cuda": backend/vulkan/kernels/
// reduction-prologues.js). A reduction of a value that a fused group computes reads a copy of the
// group's members that value needs, from the group's inputs, which its kernel works out as it
// loads them: the value is never written out and read back. And the group, no longer read by the
// reduction, is free to join the work after it, which reads the reduction's result: without the
// copy that would have been a cycle. A batch normalization's gradient wrote the masked gradient,
// x̂ and their product in float32 for two reductions and its last kernel to read back; now its
// reductions read the mask, the gradient and x in their own dtypes, and the last kernel works the
// rest out again.
//
// It runs between two fusions (core/runtime/executable/sides.js): copiesForReductions() takes the
// groups of the first, and adds the copies to the program, each copy's members under a key of its
// own so that the second fusion groups them alone; startReductions() then joins each reduction
// with the group of its copy. The plan runs a reduction and its copy apart at a batch size its
// kernel does not take (core/runtime/executable/units.js).

import { getDType } from "../dtype/index.js";
import { sameShape } from "../graph/shape.js";
import { usedInstructions } from "./program/index.js";

// The bytes of a value's element.
const bytesOf = (value) => getDType(value.dtype).bits / 8;

/**
 * The program with a copy of the element-wise work that each reduction chosen reads, from the
 * fused program `fused` (the first fusion of `program`), or null where no reduction is chosen.
 * A reduction is chosen where `chooses(reduction, unit)` says so for the fused unit that computes
 * its one input, and the copy reads no more bytes of its inputs of the value's shape than twice the
 * value's (the value's write and read that it saves): a copy that would read much more than the
 * value is not made; nor one that reads the result of an instruction that only the unit reads and
 * that `finishable(instruction, unit)` says the device would finish with the unit's work
 * (compiler/epilogues.js): read twice, that result would be written out (GPT-2's activation's
 * gradient, after its product, which its bias's sum would read). Returns { program, keys }: the new program, its copies' members in place of
 * nothing, each before its reduction, whose input they compute, and a map from each copy's
 * member and its reduction to the reduction (in the new program), their key for fusion.
 */
export function copiesForReductions(program, fused, chooses, finishable = () => false) {
    const { values } = program;
    // Value -> the fused unit that computes it; the instruction (not fused) that does; the units that read it.
    const unitOf = new Map();
    const madeBy = new Map();
    const readers = new Map();
    for (const unit of fused.instructions) {
        if (unit.fused) {
            unit.members.forEach((member) => unitOf.set(member.output, unit));
        } else {
            madeBy.set(unit.output, unit);
        }
        new Set(unit.inputs).forEach((input) => readers.set(input, [...(readers.get(input) ?? []), unit]));
    }
    // True if a unit's input is a result that the device would finish with the unit's work.
    const finished = (unit) => unit.inputs.some((input) => madeBy.has(input) && readers.get(input).length === 1 && finishable(madeBy.get(input), unit));
    const added = [];
    const keys = new Map();
    const instructions = [];
    for (const instruction of program.instructions) {
        const [input] = instruction.inputs;
        const unit = instruction.inputs.length === 1 && !instruction.elementwise ? unitOf.get(input) : undefined;
        const cone = unit === undefined ? null : coneOf(unit, input, values);
        if (cone === null || finished(unit) || !chooses(instruction, unit)) {
            instructions.push(instruction);
            continue;
        }
        const copied = new Map();
        const copies = cone.map((member) => {
            const output = values.length + added.length;
            added.push({ ...values[member.output] });
            copied.set(member.output, output);
            return { ...member, "inputs": member.inputs.map((index) => copied.get(index) ?? index), output, "recomputed": false };
        });
        const reduction = { ...instruction, "inputs": [copied.get(input)] };
        copies.forEach((copy) => keys.set(copy, reduction));
        keys.set(reduction, reduction);
        instructions.push(...copies, reduction);
    }
    if (keys.size === 0) {
        return null;
    }
    // Without the work that only a reduction read, which its copy now computes.
    const copied = { ...program, "values": [...values, ...added] };
    return { "program": { ...copied, "instructions": usedInstructions(copied, instructions) }, keys };
}

// The members of a fused unit that a value it computes needs, in order, or null where they read
// more bytes of values of its shape than twice its own.
function coneOf(unit, value, values) {
    const needed = new Set([value]);
    const cone = [];
    for (let k = unit.members.length - 1; k >= 0; k--) {
        const member = unit.members[k];
        if (needed.has(member.output)) {
            cone.unshift(member);
            member.inputs.forEach((input) => needed.add(input));
        }
    }
    const produced = new Set(cone.map((member) => member.output));
    const read = [...needed].filter((index) => !produced.has(index) && sameShape(values[index].shape, values[value].shape));
    const bytes = read.reduce((sum, index) => sum + bytesOf(values[index]), 0);
    return cone.length > 0 && bytes <= 2 * bytesOf(values[value]) ? cone : null;
}

/**
 * Returns the fused program with each reduction of `keys` (copiesForReductions()) joined with the
 * fused unit of its copy, where that unit computes its input alone and nothing else reads it:
 * { fused: true, reduction, members, inputs, outputs: [the reduction's result], scopes, group },
 * in the reduction's place; `group` is the copy's unit as it was (to run apart).
 */
export function startReductions(fused, keys) {
    const joined = new Map();
    const readers = new Map();
    for (const unit of fused.instructions) {
        for (const input of new Set(unit.inputs)) {
            readers.set(input, (readers.get(input) ?? 0) + 1);
        }
    }
    const leaving = new Set([...fused.fetches, ...fused.assigns.map((assign) => assign.value)]);
    for (const unit of fused.instructions) {
        if (!unit.fused || unit.product || keys.get(unit.members[0]) === undefined) {
            continue;
        }
        const reduction = keys.get(unit.members[0]);
        const [input] = reduction.inputs;
        if (unit.outputs.length === 1 && unit.outputs[0] === input && readers.get(input) === 1 && !leaving.has(input)) {
            joined.set(reduction, unit);
        }
    }
    if (joined.size === 0) {
        return fused;
    }
    const groups = new Set(joined.values());
    const instructions = fused.instructions.filter((unit) => !groups.has(unit)).map((unit) => {
        const group = joined.get(unit);
        return group === undefined ? unit : {
            "fused": true,
            "reduction": unit,
            "members": group.members,
            "inputs": group.inputs,
            "outputs": [unit.output],
            "scopes": [...new Set([...group.scopes, ...unit.scopes])],
            group
        };
    });
    return { ...fused, instructions };
}
