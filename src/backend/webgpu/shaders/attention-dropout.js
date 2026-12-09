// Dropout in the GPU kernels of attentionDropout and attentionDropoutGrad (attention.js,
// attention-grad.js), as their decompositions draw it (ops/definitions/composite/
// attention-dropout.js) and the CPU kernels do (backend/js/kernels/attention-dropout.js): the
// weight of step i and position j of head h of sample b is dropped where number
// ((b * heads + h) * steps + i) * positions + j of randomUniform's draw of the step, the seed and
// the stream is below the rate, and kept otherwise, times 1 / (1 - rate). The numbers are
// Philox's (random.js), four to a block, numbered with 64 bits: an invocation keeps the last block
// it drew while it walks over the positions of its step in order. attentionDropoutGrad's first
// pass writes what it draws as bits into scratch memory, after the steps' statistics, for the
// passes after it, whose walks over the steps could not keep a block. The seed, the stream and
// the rate are a constant of the kernel, `dropout`, not part of the shaders: layers of the same
// shapes share their pipelines, as they do without dropout.

import { hashString } from "../../../core/random.js";
import { PHILOX } from "./random.js";

// The bits of a step's pairs that a vec4u holds, a word of 32 positions in each component.
export const BITS = 128;

// The WGSL bool of whether pair j of a step is dropped: from `chunk`, the vec4u of the step's bits
// that holds j's, or from the step's bits in scratch memory, which start at vec4u `at`.
export const droppedBit = (chunk, j) => `(${chunk}[(${j} / 32u) % 4u] & (1u << (${j} % 32u))) != 0u`;
export const bitAt = (at, j) => droppedBit(`stats[${at} + ${j} / ${BITS}u]`, j);

/**
 * The constant of the kernels of `node`, which their shaders bind as `dropout` (declarations() in
 * attention.js): the seed and the stream, Philox's key; the limit, below which the top 24 bits
 * of a word k make a number k 2^-24 below the rate in float32; and the bits of the float32 scale.
 */
export function dropoutConstants(node) {
    const { rate, seed, stream } = node.attrs;
    const scale = new Uint32Array(Float32Array.of(1 / (1 - rate)).buffer)[0];
    return [{ "values": Uint32Array.of(seed, hashString(stream), Math.ceil(Math.fround(rate) * 2 ** 24), scale), "dtype": "uint32" }];
}

/**
 * The module's WGSL for dropout: Philox, and dropped(first, j), whether pair j of a step whose
 * numbers start at `first` (64 bits: low, high) is dropped, which keeps the block it drew last in
 * private memory. `step` is the buffer of the step.
 */
export function dropoutFunctions(step) {
    return [
        PHILOX,
        "",
        "var<private> drawn = vec2u(0xffffffffu);",
        "var<private> words = vec4u(0u);",
        "",
        "fn dropped(first: vec2u, j: u32) -> bool {",
        "    let low = first.x + j;",
        "    let high = first.y + select(0u, 1u, low < j);",
        "    let block = vec2u((low >> 2u) | (high << 30u), high >> 2u);",
        "    if (any(block != drawn)) {",
        "        drawn = block;",
        `        words = philox(vec4u(block, ${step}[0], 0u), dropout.xy);`,
        "    }",
        "    return (words[3u - low % 4u] >> 8u) < dropout.z;",
        "}"
    ].join("\n");
}

// The line that sets `numbers`: where the numbers of step `row` of head h of sample b start.
export function numbersLine({ heads, steps, positions }, row) {
    const index = `(b * ${heads}u + h) * ${steps}u + ${row}`;
    return `let numbers = vec2u((${index}) * ${positions}u, mulHigh(${index}, ${positions}u));`;
}

// The WGSL of what weight `value` adds where `drop` (a bool) says whether dropout drops it: 0, or
// the weight scaled, as keptPairs() in ops/definitions/composite/attention.js.
export const kept = (value, drop) => `select(${value} * bitcast<f32>(dropout.w), 0.0, ${drop})`;

/**
 * The lines of attentionDropoutGrad's first pass that draw for the step `row` (its statistics'
 * index `index`) and write its bits from `bitsAt` (vec4u `bitsAt + index * chunks` on), for every
 * pair that needs a draw: under the causal mask, the positions up to the step, unless it sees none
 * (`seen`), when every weight is alike; without, all. The others' bits are 0.
 */
export function drawLines(geometry, index, bitsAt) {
    const { positions, causal } = geometry;
    const chunks = Math.ceil(positions / BITS);
    return [
        numbersLine(geometry, "row"),
        `let needed = ${causal ? `select(${positions}u, min(row + 1u, ${positions}u), seen)` : `${positions}u`};`,
        `let bits = ${bitsAt}u + ${index} * ${chunks}u;`,
        `for (var c = 0u; c < ${chunks}u; c++) {`,
        "    var chunk = vec4u(0u);",
        `    for (var k = 0u; k < ${BITS}u && c * ${BITS}u + k < needed; k++) {`,
        `        if (dropped(numbers, c * ${BITS}u + k)) {`,
        "            chunk[k / 32u] |= 1u << (k % 32u);",
        "        }",
        "    }",
        "    stats[bits + c] = chunk;",
        "}"
    ];
}
