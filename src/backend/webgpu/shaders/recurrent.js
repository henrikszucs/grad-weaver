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
// long: each warp then runs both activations, and a quarter of its lanes make the states.) A masked
// step keeps the states as they were; the first step read has no state's product (its state is
// zeros), as the decomposition, which the CPU runs, has none. Larger layers and the activations they
// do not calculate (recurrent-parts.js) run the decomposition (recurrentCost()).

import { getDType } from "../../../core/dtype/index.js";
import { shaderFor } from "../wgsl/index.js";
import { ACTIVATIONS, headLines, INVOCATIONS, sequenceOf, stepLines } from "./recurrent-parts.js";

/**
 * True if the kernels take an lstm or gru node, its values float32 (their dtype): up to 256 columns
 * of the gates, the state's products in the values' dtype (no precision plan's 16 bits), and
 * activations they calculate.
 */
export function recurrentTakes({ attrs, inputs }) {
    const { productDType, activation, recurrentActivation } = attrs;
    return inputs[0].shape[2] <= INVOCATIONS && (productDType === null || getDType(productDType).name === "float32")
        && Object.hasOwn(ACTIVATIONS, activation) && Object.hasOwn(ACTIVATIONS, recurrentActivation);
}

/** The kernels' cost: Infinity where they do not take the node, which then runs the decomposition. */
export const recurrentCost = (node) => (recurrentTakes(node) ? 0.5 : Infinity);

// An LSTM's step after the product: the gates (input, forget, candidate, output), then the states.
function lstmLines({ units, steps, act, gateAct, allowed }) {
    return [
        "        let sum = select(x + product, x, i == 0u);",
        `        if (j / ${units}u == 2u) {`,
        `            gates[j] = ${act("sum")};`,
        "        } else {",
        `            gates[j] = ${gateAct("sum")};`,
        "        }",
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

// A GRU's step of resetAfter after the product: the update and reset gates, the state's part of the
// candidate (which the reset gate scales) and the input's, then the state.
function gruLines({ units, steps, act, gateAct, allowed }) {
    return [
        "        let inner = select(product + bias, bias, i == 0u);",
        `        if (j < ${2 * units}u) {`,
        `            gates[j] = ${gateAct("x + inner")};`,
        "        } else {",
        "            gates[j] = inner;",
        `            fresh[j - ${2 * units}u] = x;`,
        "        }",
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

/** The kernel's pass for an lstm or gru node: { passes, scratch }. */
export function recurrentPasses(node, target) {
    const shader = shaderFor(target);
    const sequence = sequenceOf(node, shader);
    const { gru, batch, steps, columns, units, grid } = sequence;
    const lines = [
        ...shader.buffers(node.inputs.map((input) => input.dtype), [node.output.dtype]),
        "",
        `var<workgroup> state: array<f32, ${units}>;`,
        `var<workgroup> gates: array<f32, ${columns}>;`,
        ...(gru ? [`var<workgroup> fresh: array<f32, ${units}>;`] : []),
        "",
        `@compute @workgroup_size(${columns})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) j: u32) {",
        ...headLines(sequence, "j"),
        ...(gru ? [] : ["    var cell = 0.0;"]),
        // Read only by this invocation until the first step's barriers: a masked first step keeps it.
        `    if (j < ${units}u) {`,
        "        state[j] = 0.0;",
        "    }",
        `    for (var i = 0u; i < ${steps}u; i++) {`,
        ...stepLines(sequence, "j", (k) => `state[${k}]`),
        ...(gru ? gruLines : lstmLines)(sequence),
        "        workgroupBarrier();",
        "    }",
        "}"
    ];
    return { "passes": [{ "source": shader.source(lines), "workgroups": grid.workgroups, "count": batch }], "scratch": 0 };
}
