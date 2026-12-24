// The kernel of lstm and gru (ops/definitions/composite/recurrent.js) on the GPU, of float32: a
// layer's whole sequence in one dispatch, as cuDNN runs it ("The kernel" of
// docs/plans/done/2026-12-23-recurrent-layers-as-one-op.md). A workgroup takes a sample: samples do not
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
// activations are functions of the shader (recurrent-activations.js), every one the op takes. Of a
// precision plan's products in 16 bits, the state, the weights and each product's sum are rounded to
// them, as the decomposition rounds them: the state kept in workgroup memory a second time, rounded,
// for the next step's products, and the weights as they are loaded, or on a target of `roundedCopy`
// read from a copy that a pass before the walk rounds (roundedPass()). Layers of more than 128 units
// run the decomposition (recurrentCost()). A long sequence is walked in parts, a dispatch each
// (partsOf()), each part starting from the states the part before wrote to the result.

import { perElement, shaderFor, usesOf } from "../wgsl/index.js";
import { ACTIVATIONS, activationLines } from "./recurrent-activations.js";
import { guarded, headLines, mineOf, occupancyOf, partsOf, partWorkgroups, sequenceOf, stepLines, UNITS } from "./recurrent-parts.js";

/**
 * True if the kernels take an lstm or gru node, its values float32 (their dtype), its state's
 * products in them or in a precision plan's 16 bits: up to 128 units (UNITS), and activations they
 * calculate (every one the op takes).
 */
export function recurrentTakes({ attrs, inputs }) {
    const { activation, recurrentActivation } = attrs;
    return inputs[1].shape[0] <= UNITS && Object.hasOwn(ACTIVATIONS, activation) && Object.hasOwn(ACTIVATIONS, recurrentActivation);
}

/** The kernels' cost: Infinity where they do not take the node, which then runs the decomposition. */
export const recurrentCost = (node) => (recurrentTakes(node) ? 0.5 : Infinity);

// Of 16-bit products, the unit's state rounded to them for the next step's (`held`), indented by
// `indent`.
const heldLines = ({ half, narrow }, indent) => (half === null ? [] : [`${indent}held[j] = ${narrow("state[j]")};`]);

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
        ...heldLines(sequence, "            "),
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
        ...heldLines(sequence, "            "),
        `            output0[(b * ${steps}u + t) * ${units}u + j] = state[j];`,
        "        }"
    ];
}

// The states before the first step of a part but the first: those the part before wrote, after the
// step read before the part's first, in the result.
function resumeLines(sequence) {
    const { gru, steps, units, states, stepAt } = sequence;
    return [
        "        if (start > 0u) {",
        `            let at = (b * ${steps}u + ${stepAt("start - 1u")}) * ${states * units}u + j;`,
        "            state[j] = output0[at];",
        ...heldLines(sequence, "            "),
        ...(gru ? [] : [`            cell = output0[at + ${units}u];`]),
        "        }"
    ];
}

// Of products in 16 bits on a target of `roundedCopy`, the pass before the walk: the recurrent
// kernel rounded to them, into scratch memory, whence the walk reads its weights. Rounding its
// registers as it loaded them, the forward kernel of the zoo's bfloat16 LSTM took 0.229 ms of an RTX
// 3090 on "vulkan", 0.116 ms so (float32's 0.094), as though NVIDIA's compiler loaded and rounded them
// again at each step; on "webgpu" 0.145 ms, and 0.205 ms so.
function roundedPass(node, { units, columns, half }, target) {
    const shader = shaderFor(target);
    const count = units * columns;
    const main = perElement(count, shader.maxWorkgroups);
    const lines = [
        ...shader.buffers([node.inputs[1].dtype], []),
        "@group(0) @binding(1) var<storage, read_write> scratch: array<f32>;",
        "",
        ...main.lines,
        `    scratch[i] = ${shader.round("input0[i]", half)};`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, count, "inputs": [1], "result": false };
}

/**
 * The kernel's passes for an lstm or gru node, a part of its sequence each, after the recurrent
 * kernel's copy rounded where it is read from one (`copied`, roundedPass()): { passes, scratch }.
 */
export function recurrentPasses(node, target) {
    const shader = shaderFor(target);
    const sequence = sequenceOf(node, shader, target);
    const { gru, batch, steps, columns, units, grid, invocations, copied } = sequence;
    const parts = partsOf(steps, target);
    const several = parts.count > 1;
    const inputs = node.inputs.map((input) => input.dtype);
    const lines = [
        ...(copied
            ? [
                ...shader.buffers(inputs, []),
                `@group(0) @binding(${inputs.length}) var<storage, read> scratch: array<f32>;`,
                `@group(0) @binding(${inputs.length + 1}) var<storage, read_write> output0: array<f32>;`
            ]
            : shader.buffers(inputs, [node.output.dtype])),
        "",
        ...activationLines(shader, sequence, false),
        `var<workgroup> state: array<f32, ${units}>;`,
        `var<workgroup> gates: array<f32, ${columns}>;`,
        ...(gru ? [`var<workgroup> fresh: array<f32, ${units}>;`] : []),
        ...(sequence.half === null ? [] : [`var<workgroup> held: array<f32, ${units}>;`]),
        "",
        `@compute @workgroup_size(${invocations})`,
        `fn main(@builtin(workgroup_id) group: vec3u, ${several ? "@builtin(num_workgroups) groups: vec3u, " : ""}@builtin(local_invocation_index) j: u32) {`,
        // The recurrent kernel is bound as every input is, and read from its copy.
        ...(copied ? usesOf(["input1"]) : []),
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
    const walks = partWorkgroups(grid.workgroups, parts).map((workgroups) => ({ source, workgroups, "count": batch, "occupancy": occupancyOf(sequence) }));
    return copied ? { "passes": [roundedPass(node, sequence, target), ...walks], "scratch": 4 * units * columns } : { "passes": walks, "scratch": 0 };
}
