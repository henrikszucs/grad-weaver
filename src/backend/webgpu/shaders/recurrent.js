// The kernel of lstm and gru (ops/definitions/composite/recurrent.js) on the GPU, for float32: a
// layer's whole sequence in one dispatch, as cuDNN runs it ("The kernel" of
// docs/plans/2026-12-23-recurrent-layers-as-one-op.md). A workgroup takes a sample: samples do not
// depend on each other, so no workgroup waits for another (neither WebGPU nor Vulkan promises that
// workgroups run together). It walks the sample's time steps in a loop: an invocation a column of
// the gates keeps its column of the recurrent kernel in registers, adds the state's product to its
// part of the input's (in four sums, as fma()s, the next step's part loaded ahead) and applies its
// gate's function; after a barrier, an invocation a unit makes the unit's states from its gates and
// writes them to the result and to workgroup memory; after a barrier, the next step. (A unit's gates
// side by side in a subgroup, gathered by shuffles with one barrier a step, took 1.2 to 2 times as
// long: each warp then runs both activations, and a quarter of its lanes make the states.) Of more
// than 256 columns (an LSTM of more than 64 units, a GRU of more than 85) an invocation takes two
// (widthOf()): the first's weights in registers, the second's read from memory at each step, where
// the caches hold them. A masked step keeps the states as they were; the first step read has no
// state's product (its state is zeros), as the decomposition, which the CPU runs, has none. Its
// activations are functions of the shader (recurrent-activations.js), every one the op takes. Layers
// of more than 128 units run the decomposition (recurrentCost()). A long sequence is walked in
// parts, a dispatch each (partsOf()), each part starting from the states the part before wrote to
// the result.

import { getDType } from "../../../core/dtype/index.js";
import { shaderFor } from "../wgsl/index.js";
import { ACTIVATIONS, activationLines } from "./recurrent-activations.js";
import { guarded, headLines, mineOf, occupancyOf, partsOf, partWorkgroups, sequenceOf, stepLines, UNITS } from "./recurrent-parts.js";

/**
 * True if the kernels take an lstm or gru node, its values float32 (their dtype): up to 128 units
 * (UNITS), the state's products in the values' dtype (no precision plan's 16 bits), and activations
 * they calculate (every one the op takes).
 */
export function recurrentTakes({ attrs, inputs }) {
    const { productDType, activation, recurrentActivation } = attrs;
    return inputs[1].shape[0] <= UNITS && (productDType === null || getDType(productDType).name === "float32")
        && Object.hasOwn(ACTIVATIONS, activation) && Object.hasOwn(ACTIVATIONS, recurrentActivation);
}

/** The kernels' cost: Infinity where they do not take the node, which then runs the decomposition. */
export const recurrentCost = (node) => (recurrentTakes(node) ? 0.5 : Infinity);

// An LSTM's step after the product: the gates of each column (input, forget, candidate, output),
// then the states.
function lstmLines(sequence) {
    const { units, steps, act, gateAct, allowed, columnAt } = sequence;
    return [
        ...mineOf(sequence).flatMap((m) => guarded(sequence, m, [
            `let sum${m} = select(x${m} + product${m}, x${m}, i == 0u);`,
            `if (${columnAt(m)} / ${units}u == 2u) {`,
            `    gates[${columnAt(m)}] = ${act(`sum${m}`)};`,
            "} else {",
            `    gates[${columnAt(m)}] = ${gateAct(`sum${m}`)};`,
            "}"
        ], "        ")),
        "        workgroupBarrier();",
        `        if (j < ${units}u) {`,
        `            let added = gates[j] * gates[${2 * units}u + j];`,
        `            let kept = select(gates[${units}u + j] * cell + added, added, i == 0u);`,
        `            if (${allowed}) {`,
        "                cell = kept;",
        `                state[j] = gates[${3 * units}u + j] * ${act("kept")};`,
        "            }",
        `            let at = (b * ${steps}u + t) * ${2 * units}u + j;`,
        "            output0[at] = state[j];",
        `            output0[at + ${units}u] = cell;`,
        "        }"
    ];
}

// A GRU's step of resetAfter after the product: of each column the update and reset gates, the
// state's part of the candidate (which the reset gate scales) and the input's; then the state.
function gruLines(sequence) {
    const { units, steps, act, gateAct, allowed, columnAt } = sequence;
    return [
        ...mineOf(sequence).flatMap((m) => guarded(sequence, m, [
            `let inner${m} = select(product${m} + bias${m}, bias${m}, i == 0u);`,
            `if (${columnAt(m)} < ${2 * units}u) {`,
            `    gates[${columnAt(m)}] = ${gateAct(`x${m} + inner${m}`)};`,
            "} else {",
            `    gates[${columnAt(m)}] = inner${m};`,
            `    fresh[${columnAt(m)} - ${2 * units}u] = x${m};`,
            "}"
        ], "        ")),
        "        workgroupBarrier();",
        `        if (j < ${units}u) {`,
        "            let update = gates[j];",
        `            let candidate = ${act(`fresh[j] + gates[${units}u + j] * gates[${2 * units}u + j]`)};`,
        "            let mixed = (1.0 - update) * candidate;",
        "            let next = select(update * state[j] + mixed, mixed, i == 0u);",
        `            if (${allowed}) {`,
        "                state[j] = next;",
        "            }",
        `            output0[(b * ${steps}u + t) * ${units}u + j] = state[j];`,
        "        }"
    ];
}

// The states before the first step of a part but the first: those the part before wrote, after the
// step read before the part's first, in the result.
function resumeLines({ gru, steps, units, states, stepAt }) {
    return [
        "        if (start > 0u) {",
        `            let at = (b * ${steps}u + ${stepAt("start - 1u")}) * ${states * units}u + j;`,
        "            state[j] = output0[at];",
        ...(gru ? [] : [`            cell = output0[at + ${units}u];`]),
        "        }"
    ];
}

/** The kernel's passes for an lstm or gru node, a part of its sequence each: { passes, scratch }. */
export function recurrentPasses(node, target) {
    const shader = shaderFor(target);
    const sequence = sequenceOf(node, shader);
    const { gru, batch, steps, columns, units, grid, invocations } = sequence;
    const parts = partsOf(steps, target);
    const several = parts.count > 1;
    const lines = [
        ...shader.buffers(node.inputs.map((input) => input.dtype), [node.output.dtype]),
        "",
        ...activationLines(shader, sequence, false),
        `var<workgroup> state: array<f32, ${units}>;`,
        `var<workgroup> gates: array<f32, ${columns}>;`,
        ...(gru ? [`var<workgroup> fresh: array<f32, ${units}>;`] : []),
        "",
        `@compute @workgroup_size(${invocations})`,
        `fn main(@builtin(workgroup_id) group: vec3u, ${several ? "@builtin(num_workgroups) groups: vec3u, " : ""}@builtin(local_invocation_index) j: u32) {`,
        ...headLines(sequence, parts),
        ...(gru ? [] : ["    var cell = 0.0;"]),
        // Of the first part read only by this invocation until the first step's barriers: a masked
        // first step keeps it. A later part's first step reads every state: a barrier.
        `    if (j < ${units}u) {`,
        "        state[j] = 0.0;",
        ...(several ? resumeLines(sequence) : []),
        "    }",
        ...(several ? ["    workgroupBarrier();"] : []),
        `    for (var i = ${several ? "start" : "0u"}; i < ${several ? "end" : `${steps}u`}; i++) {`,
        ...stepLines(sequence),
        ...(gru ? gruLines : lstmLines)(sequence),
        "        workgroupBarrier();",
        "    }",
        "}"
    ];
    const source = shader.source(lines);
    return { "passes": partWorkgroups(grid.workgroups, parts).map((workgroups) => ({ source, workgroups, "count": batch, "occupancy": occupancyOf(sequence) })), "scratch": 0 };
}
