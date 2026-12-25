// buildProgram(): the program of a step (index.js says what a program is). It walks the graph's
// nodes that the step needs, in order, and adds the work of each to the program: simplified
// (simplify.js), folded (fold.js), merged with equal work (program-builder.js), lowered
// (lower.js), or moved before a reshape (reshapes.js). usedInstructions() then drops what
// simplification left without a use.

import { getOp, requireCurrentVersion } from "../../../ops/registry.js";
import { assignedVariables } from "../../graph/assigned.js";
import { neededNodes } from "../../runtime/step.js";
import { fold, foldable } from "./fold.js";
import { lowerComposite } from "./lower.js";
import { ProgramBuilder } from "./program-builder.js";
import { beforeReshape } from "./reshapes.js";
import { simplify } from "./simplify.js";

// What a device needs to know of a variable to hold it packed: whether it is trained, its master
// dtype, and whether a node of the graph assigns it (in this step or another).
function variableFacts(graph, name) {
    const variable = graph.variables.get(name);
    return variable === undefined ? {} : { "trainable": variable.trainable, "masterDType": variable.masterDType, "assigned": assignedVariables(graph).has(name) };
}

/**
 * Builds the program of a step.
 * - lower(description): true if a composite op must be lowered, because the backend has no
 *   kernel for it. `description` is { op, attrs, inputs: [{ shape, dtype }], output: { shape,
 *   dtype } }; shapes may hold BATCH. By default nothing is lowered.
 * - recompute: true where the work that autodiff emitted again for an element-wise op's gradient
 *   (a node's `recomputed`) is kept apart from the forward pass's, so that the backward pass works
 *   it out again (a GPU, where memory is what takes the time); else it is merged with it, and the
 *   forward pass's values are kept (the CPU: shakespeare's step took 10% longer on "js" and
 *   "wasm" recomputed, and 4% less on the GPUs). Default false.
 */
export function buildProgram(graph, { fetches = [], assigns = [] }, { lower = () => false, recompute = false } = {}) {
    const needed = neededNodes(fetches, assigns);
    needed.forEach(requireCurrentVersion);
    const program = new ProgramBuilder();

    // Adds the work of an op on program values: simplified, computed now if its inputs are
    // constants, merged with equal work, or lowered if it is a composite op the backend cannot
    // run. Returns the index of the value that holds its result. Work that autodiff emitted again
    // (`recomputed`) merges only with other such work. Element-wise work on reshaped values works
    // before the reshape (beforeReshape()).
    const add = (op, version, attrs, inputs, output, scope, recomputed = false) => {
        const definition = getOp(op, version);
        if (definition.decompose !== null) {
            const description = { op, attrs, "inputs": inputs.map((index) => ({ "shape": program.values[index].shape, "dtype": program.values[index].dtype })), "output": { "shape": output.shape, "dtype": output.dtype } };
            if (foldable(program, inputs, output) || lower(description)) {
                return lowerComposite(program, definition, attrs, inputs, output, scope, (...work) => add(...work, recomputed));
            }
        }
        const before = beforeReshape(program, op, attrs, inputs, output);
        if (before !== null) {
            const inner = add(op, version, attrs, before.inputs, { "shape": before.shape, "dtype": output.dtype }, scope, recomputed);
            return add("reshape", getOp("reshape").version, { "shape": output.shape }, [inner], output, scope, recomputed);
        }
        const simplest = simplify(program, { op, attrs, inputs }, output);
        if (typeof simplest === "number") {
            return simplest;
        }
        // Recomputed work reads a cast of the forward pass's through a copy of its own, so that it
        // reads the narrower value (a bfloat16 model's x, kept anyway), where the forward pass's
        // kernel would write the wider one out for it.
        if (recomputed && simplest.inputs !== undefined) {
            simplest.inputs = simplest.inputs.map((index) => {
                const made = program.producerOf(index);
                return made?.op === "cast" && !made.recomputed ? add("cast", made.version, made.attrs, made.inputs, program.values[index], made.scopes[0] ?? null, true) : index;
            });
        }
        return fold(program, simplest, output) ?? program.addInstruction(simplest, version, output, scope, recomputed);
    };

    // Graph value -> program value index.
    const indexOf = new Map();
    const assigned = [];
    for (const node of graph.nodes) {
        if (!needed.has(node)) {
            continue;
        }
        const [output] = node.outputs;
        switch (node.op) {
            case "input":
                indexOf.set(output, program.addLeaf("input", node.attrs.name, node.attrs.shape, node.attrs.dtype));
                continue;
            case "constant":
                indexOf.set(output, program.addConstant(node.attrs.value, node.attrs.shape, node.attrs.dtype));
                continue;
            case "read":
                indexOf.set(output, program.addLeaf("variable", node.attrs.variable, output.shape, output.dtype, variableFacts(graph, node.attrs.variable)));
                continue;
            case "assign":
                assigned.push({ "variable": node.attrs.variable, "value": indexOf.get(node.inputs[0]) });
                continue;
            default:
        }

        indexOf.set(output, add(node.op, node.version, node.attrs, node.inputs.map((input) => indexOf.get(input)), output, node.scope, recompute && node.recomputed));
    }

    const built = {
        "values": program.values,
        "instructions": program.instructions,
        "fetches": fetches.map((fetch) => indexOf.get(fetch)),
        "assigns": assigned
    };
    return { ...built, "instructions": usedInstructions(built, built.instructions) };
}

/**
 * The instructions of `instructions` whose results a program's fetches or assignments need, in
 * order: simplification and rewriting can leave some that nothing uses any more.
 */
export function usedInstructions(program, instructions) {
    const used = new Set([...program.fetches, ...program.assigns.map((assign) => assign.value)]);
    const kept = [];
    for (let i = instructions.length - 1; i >= 0; i--) {
        if (used.has(instructions[i].output)) {
            instructions[i].inputs.forEach((input) => used.add(input));
            kept.push(instructions[i]);
        }
    }
    return kept.reverse();
}
