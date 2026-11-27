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
 * `canFuse(instruction, program)` says whether the backend can generate code for an instruction.
 */
export function fuse(program, canFuse) {
    const { values, instructions } = program;

    // Value -> the group that computes it. Values that come from outside have none.
    const groupOf = new Map();
    const groups = [];

    for (const instruction of instructions) {
        const fusable = instruction.elementwise && canFuse(instruction, program);
        const inputGroups = instruction.inputs.map((input) => groupOf.get(input)).filter(Boolean);
        let group = null;
        if (fusable) {
            // Join the group of an input, if that group is fusable, has the same result shape,
            // and joining cannot create a cycle. A group runs as one unit, so it would be a
            // cycle if the group came to need a result of a group that needs the group.
            group = inputGroups.find((candidate) => candidate.fusable
                && sameShape(candidate.shape, values[instruction.output].shape)
                && inputGroups.every((other) => other === candidate || !dependsOn(other, candidate))) ?? null;
        }
        if (group === null) {
            group = { fusable, "shape": values[instruction.output].shape, "members": [], "sources": new Set() };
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
        units.push(unitOf(group, groupOf, escaping));
    };
    groups.forEach(place);

    return { ...program, "instructions": units };
}

function unitOf(group, groupOf, escaping) {
    if (!group.fusable) {
        return group.members[0];
    }
    const inputs = [];
    for (const member of group.members) {
        for (const input of member.inputs) {
            if (groupOf.get(input) !== group && !inputs.includes(input)) {
                inputs.push(input);
            }
        }
    }
    return {
        "fused": true,
        "members": group.members,
        inputs,
        "outputs": group.members.map((member) => member.output).filter((output) => escaping.has(output)),
        "scopes": [...new Set(group.members.flatMap((member) => member.scopes))]
    };
}
