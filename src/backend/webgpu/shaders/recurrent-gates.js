// The first pass of the kernel of lstmGrad and gruGrad (recurrent-grad.js): every step's gates
// again, from the forward pass's result, as attention's gradient recomputes its weights. The state
// before each step is in the result, so that the steps do not wait for each other: an invocation
// takes a unit for a few rows (a sample's step each), the state's product with the unit's column of
// each gate (the column read once for the rows), and writes the gates to scratch memory, a row of
// 4 * units each: an LSTM's input, forget, candidate and output gates, a GRU's update and reset
// gates, its candidate and the state's part of it before the reset gate scales it (which the
// gradient of the reset gate needs); of a gate whose activation's gradient reads x, its sum in its
// place (`sum` of recurrent-activations.js). The first step read has no state's product, as the
// forward pass has none. Of products in 16 bits, the states, the weights and each product's sum are
// rounded to them, as in the forward pass. Where the walk back reads the recurrent kernel transposed
// (of two blocks an invocation, or of products in 16 bits: transposedAt() of recurrent-grad.js), the
// invocations of the first rows also write it so to scratch memory (rounded as they read it), a row
// of units each: the columns they read.

import { gridFor, shaderFor } from "../wgsl/index.js";
import { activationLines } from "./recurrent-activations.js";
import { recurrentSizes } from "./recurrent-parts.js";

// The rows an invocation takes: the column of the recurrent kernel is read once for them.
const ROWS = 4;
// The invocations of a workgroup.
const SIZE = 64;

/**
 * The pass of the gates of an lstmGrad or gruGrad node: { source, workgroups, count, inputs,
 * result }, binding the input's part of the gates, the recurrent kernel, a GRU's recurrent bias and
 * the forward pass's result, then the scratch memory it writes; and the recurrent kernel transposed
 * at `transposed` there, unless that is null.
 */
export function gatesPass(node, target, transposed) {
    const shader = shaderFor(target);
    const sizes = recurrentSizes(node, shader);
    const { gru, batch, steps, columns, units, states, reverse, act, gateAct, sums, narrow } = sizes;
    const inputs = gru ? [0, 1, 2, 4] : [0, 1, 3];
    const result = `input${inputs.length - 1}`;
    const rows = batch * steps;
    const count = Math.ceil(rows / ROWS) * units;
    const grid = gridFor(count, SIZE, shader.maxWorkgroups);
    const gates = gru ? 3 : 4;
    const each = Array.from({ "length": ROWS }, (_, r) => r);
    const parts = Array.from({ "length": gates }, (_, q) => q);
    // The read index of step t, and the step read before it.
    const readOf = (t) => (reverse ? `(${steps - 1}u - ${t})` : t);
    const before = (t) => (reverse ? `${t} + 1u` : `${t} - 1u`);
    // What is kept of a gate: its value, or where the gradient of its activation (`kind`, "activation"
    // or "recurrentActivation") reads x, its sum.
    const kept = (kind, sum) => (sums[kind] ? sum : (kind === "activation" ? act : gateAct)(sum));
    const lines = [
        ...shader.buffers(inputs.map((index) => node.inputs[index].dtype), []),
        `@group(0) @binding(${inputs.length}) var<storage, read_write> scratch: array<f32>;`,
        "",
        ...activationLines(shader, sizes, false),
        `@compute @workgroup_size(${SIZE})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {",
        `    let id = (group.x + group.y * ${grid.stride}u) * ${SIZE}u + local;`,
        `    if (id >= ${count}u) {`,
        "        return;",
        "    }",
        `    let k = id % ${units}u;`,
        `    let first = (id / ${units}u) * ${ROWS}u;`,
        // Each row's own (clamped where the last invocations have fewer), its step, and where the
        // state before it starts in the result, if it has one.
        ...each.flatMap((r) => [
            `    let row${r} = min(first + ${r}u, ${rows - 1}u);`,
            `    let t${r} = row${r} % ${steps}u;`,
            `    let live${r} = ${readOf(`t${r}`)} > 0u;`,
            `    let prev${r} = (row${r} - t${r} + select(t${r}, ${before(`t${r}`)}, live${r})) * ${states * units}u;`
        ]),
        ...each.flatMap((r) => parts.map((q) => `    var a${q}_${r} = 0.0;`)),
        `    for (var kk = 0u; kk < ${units}u; kk++) {`,
        ...parts.map((q) => `        let w${q} = ${narrow(`input1[kk * ${columns}u + ${q * units}u + k]`)};`),
        ...(transposed === null ? [] : ["        if (first == 0u) {", ...parts.map((q) => `            scratch[${transposed}u + (${q * units}u + k) * ${units}u + kk] = w${q};`), "        }"]),
        ...each.flatMap((r) => [
            `        let h${r} = select(0.0, ${narrow(`${result}[prev${r} + kk]`)}, live${r});`,
            ...parts.map((q) => `        a${q}_${r} = fma(h${r}, w${q}, a${q}_${r});`)
        ]),
        "    }",
        ...each.flatMap((r) => [
            `    if (first + ${r}u < ${rows}u) {`,
            `        let x = row${r} * ${columns}u + k;`,
            `        let at = row${r} * ${4 * units}u + k;`,
            ...(gru
                ? [
                    `        let innerZ = ${narrow("a0_R")} + input2[k];`,
                    `        let innerR = ${narrow("a1_R")} + input2[${units}u + k];`,
                    `        let innerN = ${narrow("a2_R")} + input2[${2 * units}u + k];`,
                    `        let reset = ${gateAct(`input0[x + ${units}u] + innerR`)};`,
                    `        scratch[at] = ${kept("recurrentActivation", "input0[x] + innerZ")};`,
                    `        scratch[at + ${units}u] = ${sums.recurrentActivation ? `input0[x + ${units}u] + innerR` : "reset"};`,
                    `        scratch[at + ${2 * units}u] = ${kept("activation", `input0[x + ${2 * units}u] + reset * innerN`)};`,
                    `        scratch[at + ${3 * units}u] = innerN;`
                ].map((line) => line.replaceAll("_R", `_${r}`))
                : parts.map((q) => `        scratch[at + ${q * units}u] = ${kept(q === 2 ? "activation" : "recurrentActivation", `input0[x + ${q * units}u] + ${narrow(`a${q}_${r}`)}`)};`)),
            "    }"
        ]),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count, inputs, "result": false };
}
