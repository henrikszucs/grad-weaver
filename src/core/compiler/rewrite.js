// Rewrite rules: a pattern of instructions that a backend runs faster as one op, with a kernel of
// its own (see "Hardware-specific optimization" in docs/plans/2026-11-27-core-architecture.md). The
// replacement is a composite op whose decomposition is the pattern, so a rewrite changes how a step
// is computed, never what: on "js" the replacement's kernel gives the pattern's results bit for
// bit, as every kernel of a composite op must.
//
// Rules apply to a compiled program (core/compiler/program/) for one backend, after autodiff,
// so they see the backward pass too, and saved models never hold their replacements. A rule
// applies only where the backend can run its replacement, and only where no value computed
// inside the pattern is used outside it: a rewrite must not remove a value that something else
// needs. The built-in rules are in ops/rewrites.js.

import { sameDType } from "../dtype/index.js";
import { formatShape, sameShape } from "../graph/shape.js";
import { getOp } from "../../ops/registry.js";
import { resolveAttributes } from "../../ops/attributes.js";

// name -> rule
const rules = new Map();

/**
 * Registers a rewrite rule:
 * - name, version: what the rule is called (a compile cache will key on these)
 * - replacement:   the name of the op that replaces the pattern; a composite op, whose
 *                  decomposition is the pattern
 * - priority:      rules are tried from the highest (default 0), then by name, so that a rule
 *                  for a larger pattern can go before one for a part of it
 * - match(instruction, view): null, or { nodes, inputs, attrs } if `instruction` ends the
 *                  pattern: `nodes`, the instructions the replacement takes the place of (the
 *                  matched one last); `inputs`, the value indices it takes; `attrs`, its
 *                  attributes. `view` has `values` (the program's), `producer(value)` (the
 *                  instruction that computes a value, or undefined) and `uses(value)` (how many
 *                  instructions use it, plus one for each fetch and assignment of it).
 */
export function registerRewrite(rule) {
    const { name, version = 1, replacement, priority = 0, match } = rule ?? {};
    if (typeof name !== "string" || name === "") {
        throw new TypeError("A rewrite rule needs a non-empty name.");
    }
    if (rules.has(name)) {
        throw new Error(`Rewrite rule "${name}" is already registered.`);
    }
    if (!Number.isInteger(version) || version < 1 || !Number.isFinite(priority) || typeof match !== "function") {
        throw new TypeError(`Rewrite rule "${name}" needs a positive integer version, a numeric priority and a match function.`);
    }
    if (getOp(replacement).decompose === null) {
        throw new TypeError(`Rewrite rule "${name}": its replacement "${replacement}" must be a composite op, whose decomposition is the pattern.`);
    }
    rules.set(name, Object.freeze({ name, version, replacement, priority, match }));
}

// The rules in the order they are tried.
export function listRewrites() {
    return [...rules.values()].sort((a, b) => b.priority - a.priority || (a.name < b.name ? -1 : 1));
}

/**
 * The program with the rewrite rules applied. Wherever a rule matches, nothing outside the
 * pattern uses a value computed inside it, and `canRun(description)` says the backend can run
 * the replacement, the pattern's instructions become one instruction of the replacement op.
 * `description` is { op, attrs, inputs: [{ shape, dtype }], output: { shape, dtype } }.
 * `keep(op)` names ops that must stay as they are (a kernel forced by name).
 */
export function rewriteProgram(program, { canRun, keep = () => false }) {
    const { values } = program;
    let { instructions } = program;
    for (const rule of listRewrites()) {
        // Each replacement removes instructions, so this ends.
        for (;;) {
            const producer = new Map(instructions.map((instruction) => [instruction.output, instruction]));
            const uses = new Map();
            const use = (index) => uses.set(index, (uses.get(index) ?? 0) + 1);
            instructions.forEach((instruction) => instruction.inputs.forEach(use));
            program.fetches.forEach(use);
            program.assigns.forEach((assign) => use(assign.value));
            const view = { values, "producer": (index) => producer.get(index), "uses": (index) => uses.get(index) ?? 0 };
            let applied = null;
            for (const instruction of instructions) {
                const found = rule.match(instruction, view);
                const replacement = found && replacementOf(rule, found, instruction, view, { canRun, keep });
                if (replacement) {
                    applied = { "nodes": new Set(found.nodes), replacement, instruction };
                    break;
                }
            }
            if (applied === null) {
                break;
            }
            instructions = instructions.flatMap((instruction) => {
                if (instruction === applied.instruction) {
                    return [applied.replacement];
                }
                return applied.nodes.has(instruction) ? [] : [instruction];
            });
        }
    }
    return { ...program, "instructions": withoutUnused(program, instructions) };
}

// A replacement may read what an instruction outside its pattern reads (matmulTransposed reads
// the input of a transpose): an instruction whose result nothing uses any more then goes.
function withoutUnused(program, instructions) {
    const used = new Set([...program.fetches, ...program.assigns.map((assign) => assign.value)]);
    const kept = [];
    for (let i = instructions.length - 1; i >= 0; i--) {
        if (used.has(instructions[i].output)) {
            instructions[i].inputs.forEach((input) => used.add(input));
            kept.unshift(instructions[i]);
        }
    }
    return kept;
}

// The instruction that replaces a match, or null if the match cannot be taken.
function replacementOf(rule, { nodes, inputs, attrs = {} }, instruction, view, { canRun, keep }) {
    if (!Array.isArray(nodes) || nodes.at(-1) !== instruction || !Array.isArray(inputs)) {
        throw new Error(`Rewrite rule "${rule.name}" must list the matched instruction last in "nodes", and give "inputs".`);
    }
    if (nodes.some((node) => keep(node.op))) {
        return null;
    }
    // No lost values: what the pattern computes on the way is used only inside it.
    const inside = new Map();
    for (const node of nodes) {
        node.inputs.forEach((index) => inside.set(index, (inside.get(index) ?? 0) + 1));
    }
    if (nodes.slice(0, -1).some((node) => view.uses(node.output) !== (inside.get(node.output) ?? 0))) {
        return null;
    }
    const op = getOp(rule.replacement);
    const resolved = resolveAttributes(op, attrs);
    const description = {
        "op": op.name,
        "attrs": resolved,
        "inputs": inputs.map((index) => ({ "shape": view.values[index].shape, "dtype": view.values[index].dtype })),
        "output": { "shape": view.values[instruction.output].shape, "dtype": view.values[instruction.output].dtype }
    };
    // The replacement must give what the pattern gave: a rule that gets this wrong is a bug.
    const shape = op.shape(description.inputs.map((input) => input.shape), resolved);
    const dtype = op.dtype(description.inputs.map((input) => input.dtype), resolved);
    if (!sameShape(shape, description.output.shape) || !sameDType(dtype, description.output.dtype)) {
        throw new Error(`Rewrite rule "${rule.name}" replaces a result of ${formatShape(description.output.shape)} ${description.output.dtype} with "${op.name}", which gives ${formatShape(shape)} ${dtype}.`);
    }
    if (!canRun(description)) {
        return null;
    }
    const scopes = [...new Set(nodes.flatMap((node) => node.scopes))];
    return {
        "op": op.name,
        "version": op.version,
        "attrs": resolved,
        "inputs": [...inputs],
        "output": instruction.output,
        "passthrough": op.passthrough,
        "elementwise": op.elementwise,
        scopes
    };
}
