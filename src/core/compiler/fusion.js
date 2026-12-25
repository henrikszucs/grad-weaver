// Element-wise fusion: groups connected element-wise instructions, so that one generated
// kernel computes the whole group in a single pass over memory, without buffers in between.
// See "Generated and hand-tuned kernels" in docs/plans/2026-11-27-core-architecture.md.
//
// A group is a set of element-wise instructions with the same result shape. Values that are
// also needed outside the group become outputs of the group; the rest never leave it. An
// instruction joins the groups of its inputs, and merges them where that makes no cycle: chains
// that start apart and meet (the updates of an optimizer, from a gradient and from variables)
// become one group. An instruction that autodiff emitted again for a gradient (`recomputed`:
// core/compiler/autodiff.js) joins only groups that hold such an instruction, which the
// instructions that read it may join: it works its value out again in the backward pass's kernel,
// where the forward pass's would have kept it for that kernel to read. A group that holds one is
// the backward pass's (recomputed work comes after all of the forward pass's, and no instruction
// of the forward pass reads it): one that only backward work joined, which recomputed work may
// join again (a batch normalization's gradient's last kernel, x̂ worked out again, with the kernel
// before that worked it out for its sums, where only groups of recomputed instructions were
// joined, and that kernel wrote x̂ in float32 for the last).

import { sameShape } from "../graph/shape.js";
import { FusionGroups } from "./fusion-order.js";

// True if the groups `joined`, made one group with an instruction that reads from the groups
// `inputGroups`, would need a result of their own through a group outside them. What one of
// them reads cannot need that one itself (the groups have no cycle), so it is asked only about
// the others.
function makesCycle(groups, joined, inputGroups) {
    const needs = (source, others) => !joined.includes(source) && others.some((group) => groups.dependsOn(source, group));
    if (inputGroups.some((source) => needs(source, joined))) {
        return true;
    }
    return joined.length > 1 && joined.some((own) => {
        const others = joined.filter((group) => group !== own);
        return [...own.sources].some((source) => needs(source, others));
    });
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
    const groups = new FusionGroups();
    // Where each instruction is in the program: the order of the members of merged groups.
    const position = new Map(instructions.map((instruction, index) => [instruction, index]));
    const groupsOf = (instruction) => [...new Set(instruction.inputs.map((input) => groupOf.get(input)).filter(Boolean))];
    // The groups that hold a recomputed instruction: the backward pass's.
    const again = new Set();

    for (const instruction of instructions) {
        const fusable = instruction.elementwise && canFuse(instruction, program);
        const key = keyOf(instruction);
        let group = null;
        if (fusable) {
            // Join the groups of the inputs that are fusable, have the same key and result shape,
            // as one group, as long as that cannot create a cycle. A group runs as one unit, so it
            // would be a cycle if it came to need a result of a group that needs it.
            for (const candidate of groupsOf(instruction)) {
                if (!candidate.fusable || candidate.key !== key || !sameShape(candidate.shape, values[instruction.output].shape) || (instruction.recomputed && !again.has(candidate))) {
                    continue;
                }
                // The input groups as they are now: merging changes them.
                if (!makesCycle(groups, group === null ? [candidate] : [group, candidate], groupsOf(instruction))) {
                    if (group === null) {
                        group = candidate;
                    } else {
                        groups.merge(group, candidate, groupOf);
                        if (again.has(candidate)) {
                            again.add(group);
                        }
                    }
                }
            }
        }
        const inputGroups = groupsOf(instruction);
        if (group === null) {
            group = groups.create(fusable, key, values[instruction.output].shape);
        }
        group.members.push(instruction);
        if (instruction.recomputed) {
            again.add(group);
        }
        inputGroups.filter((other) => other !== group).forEach((other) => groups.link(group, other));
        groupOf.set(instruction.output, group);
    }

    // Values that leave the program, or that an instruction of another group reads; not `dim`,
    // which reads a value's shape alone (a batch normalization's gradient counts its samples so,
    // whose normalized float32 values its forward kernel wrote out for it, read by nothing).
    const escaping = new Set([...program.fetches, ...program.assigns.map((assign) => assign.value)]);
    for (const instruction of instructions) {
        if (instruction.op === "dim") {
            continue;
        }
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
    const done = new Set();
    // A group after its sources, depth first, on a stack of its own: a chain of groups may be
    // longer than the call stack.
    const place = (first) => {
        const pending = [first];
        while (pending.length > 0) {
            const group = pending.at(-1);
            if (!placed.has(group)) {
                placed.add(group);
                pending.push(...[...group.sources].filter((source) => !placed.has(source)).reverse());
                continue;
            }
            pending.pop();
            if (done.has(group)) {
                continue;
            }
            done.add(group);
            if (group.fusable) {
                // Merged groups hold their members group after group: in the program's order here.
                const members = group.members.sort((a, b) => position.get(a) - position.get(b));
                units.push(...splitGroup(members, escaping, limitOf(group.key)));
            } else {
                units.push(group.members[0]);
            }
        }
    };
    groups.list().forEach(place);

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
