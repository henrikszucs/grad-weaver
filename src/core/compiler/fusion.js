// Element-wise fusion: groups connected element-wise instructions, so that one generated
// kernel computes the whole group in a single pass over memory, without buffers in between.
// See "Generated and hand-tuned kernels" in docs/plans/core-architecture.md.
//
// A group is a set of element-wise instructions with the same result shape. Values that are
// also needed outside the group become outputs of the group; the rest never leave it.

import { sameShape } from "../graph/shape.js";

// True if `group` needs a result of `target`, directly or through other groups.
function dependsOn(group, target, seen = new Set()) {
    if (group === target) {
        return true;
    }
    if (seen.has(group)) {
        return false;
    }
    seen.add(group);
    for (const source of group.sources) {
        if (dependsOn(source, target, seen)) {
            return true;
        }
    }
    return false;
}

/**
 * Returns the program with its instruction list replaced by *units* in a valid order. A unit
 * is either an instruction as it was, or a fused group:
 * { fused: true, members: [instruction], inputs: [value index], outputs: [value index], scopes }.
 * - canFuse(instruction, program): whether the backend can generate code for an instruction
 * - keyOf(instruction):            only instructions with the same key share a group (a step
 *                                  that runs partly on the host and partly on a GPU groups
 *                                  each side on its own); default: one key for all
 * - limitOf(key):                  the most inputs and outputs one generated kernel can have;
 *                                  larger groups are split. Default: no limit.
 */
export function fuse(program, canFuse, { keyOf = () => null, limitOf = () => Infinity } = {}) {
    const { values, instructions } = program;

    // Value -> the group that computes it. Values that come from outside have none.
    const groupOf = new Map();
    const groups = [];

    for (const instruction of instructions) {
        const fusable = instruction.elementwise && canFuse(instruction, program);
        const key = keyOf(instruction);
        const inputGroups = instruction.inputs.map((input) => groupOf.get(input)).filter(Boolean);
        let group = null;
        if (fusable) {
            // Join the group of an input, if that group is fusable, has the same key and result
            // shape, and joining cannot create a cycle. A group runs as one unit, so it would be
            // a cycle if the group came to need a result of a group that needs the group.
            group = inputGroups.find((candidate) => candidate.fusable
                && candidate.key === key
                && sameShape(candidate.shape, values[instruction.output].shape)
                && inputGroups.every((other) => other === candidate || !dependsOn(other, candidate))) ?? null;
        }
        if (group === null) {
            group = { fusable, key, "shape": values[instruction.output].shape, "members": [], "sources": new Set() };
            groups.push(group);
        }
        group.members.push(instruction);
        inputGroups.filter((other) => other !== group).forEach((other) => group.sources.add(other));
        groupOf.set(instruction.output, group);
    }

    // Values that leave the program, or that an instruction of another group reads.
    const escaping = new Set([...program.fetches, ...program.assigns.map((assign) => assign.value)]);
    for (const instruction of instructions) {
        for (const input of instruction.inputs) {
            if (groupOf.has(input) && groupOf.get(input) !== groupOf.get(instruction.output)) {
                escaping.add(input);
            }
        }
    }

    // Groups in an order in which every group comes after the groups it reads from. The
    // joining rule guarantees that such an order exists.
    const units = [];
    const placed = new Set();
    const place = (group) => {
        if (placed.has(group)) {
            return;
        }
        placed.add(group);
        group.sources.forEach(place);
        if (group.fusable) {
            units.push(...splitGroup(group.members, escaping, limitOf(group.key)));
        } else {
            units.push(group.members[0]);
        }
    };
    groups.forEach(place);

    return { ...program, "instructions": units };
}

// The fused unit of consecutive members of a group. A value is an output if it leaves the
// group, or if a member after `members` (one of `later`) reads it.
function unitOf(members, escaping, later = []) {
    const produced = new Set(members.map((member) => member.output));
    const readLater = new Set(later.flatMap((member) => member.inputs));
    const inputs = [];
    for (const member of members) {
        for (const input of member.inputs) {
            if (!produced.has(input) && !inputs.includes(input)) {
                inputs.push(input);
            }
        }
    }
    return {
        "fused": true,
        members,
        inputs,
        "outputs": members.map((member) => member.output).filter((output) => escaping.has(output) || readLater.has(output)),
        "scopes": [...new Set(members.flatMap((member) => member.scopes))]
    };
}

// The fused units of a group: one, or several in a row if one kernel could not bind all the
// inputs and outputs. Members stay in their order, so each part only reads earlier parts.
function splitGroup(members, escaping, limit) {
    const whole = unitOf(members, escaping);
    if (whole.inputs.length + whole.outputs.length <= limit) {
        return [whole];
    }
    const parts = [];
    let start = 0;
    while (start < members.length) {
        let end = start + 1;
        const fits = (stop) => {
            const unit = unitOf(members.slice(start, stop), escaping, members.slice(stop));
            return unit.inputs.length + unit.outputs.length <= limit;
        };
        while (end < members.length && fits(end + 1)) {
            end++;
        }
        parts.push(unitOf(members.slice(start, end), escaping, members.slice(end)));
        start = end;
    }
    return parts;
}
