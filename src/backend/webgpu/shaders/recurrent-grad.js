// The kernel of lstmGrad and gruGrad (ops/definitions/composite/recurrent-grad.js) on the GPU, of
// float32: the gradient of a layer's whole sequence in two passes. The first recomputes every
// step's gates (recurrent-gates.js); the second walks the steps back from the last read, a
// workgroup a sample, as the forward kernel (recurrent.js) walks them forward. An invocation a unit
// adds the gradient of the unit's state from the result's gradient, from the step after it (the
// parts of the product below) and from what passes the step directly (a masked step's, a GRU's
// update gate's), makes the gradient of each of the unit's gates' sums, and writes them to the
// result and to workgroup memory; after a barrier, every invocation takes a gate's block of a row
// of the recurrent kernel, held in registers, for its part of the gradient of the state before the
// step (the gates' gradients times the recurrent kernel transposed); after a barrier, the step
// before. Of more than 256 columns an invocation takes two blocks, as the forward kernel takes two
// columns (widthOf()): the first held in registers, the second read at each step from a copy of the
// recurrent kernel transposed, which the first pass writes to scratch memory, so that a warp's reads
// are one. The values a step reads are loaded during the step after it. A gate's gradient through
// its activation is from its value, or where the activation's gradient reads x, from its sum, which
// the first pass then keeps (recurrent-activations.js). A masked step passes its states' gradients
// on and has none of its own; the first step read has no state's product. A long sequence is walked
// back in parts, a dispatch each (partsOf()), from the last: each part leaves the part before it the
// gradients of the states before its first step, in scratch memory. Of products in 16 bits, the
// gates' gradients and the product's whole sum are rounded to them, as its decomposition has them,
// and the registers are read from the copy transposed, which the first pass writes rounded.

import { shaderFor } from "../wgsl/index.js";
import { activationLines, valueOf } from "./recurrent-activations.js";
import { gatesPass } from "./recurrent-gates.js";
import { added, columnLines, guarded, mineOf, occupancyOf, partsOf, partWorkgroups, recurrentSizes, SUMS } from "./recurrent-parts.js";

// The values of a step that the invocation of unit k reads, loaded for the step read `ri`th into
// registers declared before the loop: an LSTM's gradients of its output and cell, what the first
// pass kept of its gates, its cell after the step and before it; a GRU's gradient of its state, what
// was kept of its gates, the state's part of its candidate and its state before the step; and
// whether the mask keeps the step.
function loadLines({ gru, steps, units, states, stepAt, before }, ri, buffers) {
    const { mask, result, gradient, maskIndex } = buffers;
    const gates = Array.from({ "length": 4 }, (_, q) => `scratch[here * ${4 * units}u + ${q * units}u + k]`);
    return [
        "{",
        `    let at = ${ri};`,
        `    let step = ${stepAt("at")};`,
        `    let here = b * ${steps}u + step;`,
        "    let live = at > 0u;",
        `    let prev = b * ${steps}u + select(step, ${before("step")}, live);`,
        `    ok = ${mask(maskIndex("step"))};`,
        ...(gru
            ? [
                `    gh = ${gradient}[here * ${units}u + k];`,
                `    vz = ${gates[0]};`,
                `    vr = ${gates[1]};`,
                `    vn = ${gates[2]};`,
                `    gi = ${gates[3]};`,
                `    hp = select(0.0, ${result}[prev * ${units}u + k], live);`
            ]
            : [
                `    gh = ${gradient}[here * ${states * units}u + k];`,
                `    gc = ${gradient}[here * ${states * units}u + ${units}u + k];`,
                ...["vi", "vf", "vg", "vo"].map((name, q) => `    ${name} = ${gates[q]};`),
                `    ct = ${result}[here * ${states * units}u + ${units}u + k];`,
                `    cp = select(0.0, ${result}[prev * ${states * units}u + ${units}u + k], live);`
            ]),
        "}"
    ];
}

// An LSTM's gradients of its gates' sums at a step kept, from dh and dc, its state's gradients.
function lstmLines(sizes) {
    const { act, actDer, gateDer, sums } = sizes;
    return [
        ...["i", "f", "o"].map((name) => `            let g${name} = ${valueOf(sizes, "recurrentActivation", `v${name}`)};`),
        `            let gg = ${valueOf(sizes, "activation", "vg")};`,
        `            let squashed = ${act("ct")};`,
        `            let dcell = ${actDer(sums.activation ? "ct" : "squashed", "dh * go")} + dc;`,
        `            ds0 = ${gateDer("vi", "dcell * gg")};`,
        `            ds1 = select(${gateDer("vf", "dcell * cp")}, 0.0, read == 0u);`,
        `            ds2 = ${actDer("vg", "dcell * gi")};`,
        `            ds3 = ${gateDer("vo", "dh * squashed")};`,
        "            carry = dcell * gf;",
        "            through = 0.0;"
    ];
}

// A GRU's at a step kept: of its update and reset gates and its candidate, the latter's state part
// (ds3, which the reset gate scales) after them.
function gruLines(sizes) {
    const { actDer, gateDer } = sizes;
    return [
        ...["z", "r"].map((name) => `            let g${name} = ${valueOf(sizes, "recurrentActivation", `v${name}`)};`),
        `            let gn = ${valueOf(sizes, "activation", "vn")};`,
        `            ds2 = ${actDer("vn", "dh * (1.0 - gz)")};`,
        `            ds0 = ${gateDer("vz", "dh * hp - dh * gn")};`,
        `            ds1 = ${gateDer("vr", "ds2 * gi")};`,
        "            ds3 = ds2 * gr;",
        "            through = dh * gz;"
    ];
}

// The invocation's parts of the gradient of the state before a step, into partials: of each of its
// blocks of a row of the recurrent kernel, the block's gates' gradients times the block, the first
// block held in registers, the second read SUMS rows an iteration of a loop from the recurrent kernel
// transposed, in scratch memory at `transposed`; each in SUMS sums.
function productLines(sizes, transposed) {
    const { units, columnAt } = sizes;
    const sums = Math.min(SUMS, units);
    const whole = units - (units % sums);
    const weight = (m, u) => `scratch[${transposed}u + (q${m} * ${units}u + ${u}) * ${units}u + k${m}]`;
    return [
        ...Array.from({ "length": sums }, (_, s) => `var s${s} = 0.0;`),
        ...Array.from({ "length": units }, (_, u) => `s${u % sums} = fma(gradients[q * ${units}u + ${u}u], w${u}, s${u % sums});`),
        `partials[j] = ${added("s", sums)};`,
        ...mineOf(sizes).slice(1).flatMap((m) => [
            ...Array.from({ "length": sums }, (_, s) => `var r${m}_${s} = 0.0;`),
            `for (var u = 0u; u < ${whole}u; u += ${sums}u) {`,
            ...Array.from({ "length": sums }, (_, s) => `    let v${s} = ${weight(m, `u + ${s}u`)};`),
            ...Array.from({ "length": sums }, (_, s) => `    r${m}_${s} = fma(gradients[q${m} * ${units}u + u + ${s}u], v${s}, r${m}_${s});`),
            "}",
            ...Array.from({ "length": units - whole }, (_, n) => `r${m}_${(whole + n) % sums} = fma(gradients[q${m} * ${units}u + ${whole + n}u], ${weight(m, `${whole + n}u`)}, r${m}_${(whole + n) % sums});`),
            ...guarded(sizes, m, [`partials[${columnAt(m)}] = ${added(`r${m}_`, sums)};`], "")
        ])
    ].map((line) => `            ${line}`);
}

// Where the recurrent kernel transposed is in scratch memory, after the gates and what the parts
// carry, of a node of two blocks an invocation, whose walk reads it, or of products in 16 bits: its
// registers too, so that where a compiler loads them again at each step (NVIDIA's of Vulkan, which
// cannot be told to give an invocation more registers), a warp's loads are one, where those of the
// recurrent kernel itself are each of a row of its own, and are not rounded again (the first pass
// writes the copy rounded: the walk of the zoo's bfloat16 LSTM 13% faster on "vulkan", 3% on
// "webgpu"); null of another node.
function transposedAt({ batch, steps, units, each, half }, parts) {
    return each > 1 || half !== null ? batch * steps * 4 * units + (parts.count > 1 ? batch * 2 * units : 0) : null;
}

// The passes that walk the steps back, a part of the sequence each, from the last (partsOf()):
// part p walks the steps read from lo to hi, back. A part but the last of the sequence starts from
// what the part after it left in scratch memory after the gates (at `carried`): the gradient of
// the state before that part's first step, and an LSTM's of its cell.
function walkPasses(node, target) {
    const shader = shaderFor(target);
    const sizes = recurrentSizes(node, shader);
    const { gru, batch, steps, columns, units, grid, invocations, narrow } = sizes;
    const parts = partsOf(steps, target);
    const several = parts.count > 1;
    const gates = gru ? 3 : 4;
    // Where the walk reads the recurrent kernel transposed, its registers too (null: of a block an
    // invocation, from the recurrent kernel itself, once). Then the recurrent kernel (bound only
    // where the registers are read from it), the mask, the forward pass's result and its gradient.
    const transposed = transposedAt(sizes, parts);
    const inputs = (gru ? [1, 3, 4, 5] : [1, 2, 3, 4]).slice(transposed === null ? 0 : 1);
    const at = transposed === null ? 1 : 0;
    const maskOne = node.inputs[gru ? 3 : 2].shape.length === 0;
    const buffers = {
        "mask": (index) => `${shader.load(`input${at}[${index}]`, "bool")} != 0u`,
        "maskIndex": (t) => (maskOne ? "0u" : `b * ${steps}u + ${t}`),
        "result": `input${at + 1}`,
        "gradient": `input${at + 2}`
    };
    const derivatives = { ...sizes, "actDer": (v, g) => `activationGradientOf(${v}, ${g})`, "gateDer": (v, g) => `gateActivationGradientOf(${v}, ${g})` };
    const width = gru ? 2 * columns : columns;
    const blocks = Array.from({ "length": gates }, (_, q) => `partials[${q * units}u + k]`);
    // Where the gradient of gate q's sum goes, and a GRU's state part of each gate after them.
    const stores = gru
        ? ["ds0", "ds1", "ds2", "ds0", "ds1", "ds3"].map((value, at) => `            output0[row * ${width}u + ${at * units}u + k] = ${value};`)
        : ["ds0", "ds1", "ds2", "ds3"].map((value, q) => `            output0[row * ${width}u + ${q * units}u + k] = ${value};`);
    const shared = (gru ? ["ds0", "ds1", "ds3"] : ["ds0", "ds1", "ds2", "ds3"]).map((value, q) => `            gradients[${q * units}u + k] = ${narrow(value)};`);
    // The gradient of the state before a step from the state's product: the blocks' sum, rounded to
    // 16 bits where the products are (the product's whole sum is, as its decomposition's gradient's).
    const product = narrow(blocks.join(" + "));
    const registers = gru ? ["gh", "vz", "vr", "vn", "gi", "hp"] : ["gh", "gc", "vi", "vf", "vg", "vo", "ct", "cp"];
    const carried = `${batch * steps * 4 * units}u + b * ${2 * units}u + k`;
    const [hi, lo] = several ? ["hi", "lo"] : [`${steps}u`, "0u"];
    const lines = [
        ...shader.buffers(inputs.map((index) => node.inputs[index].dtype), []),
        `@group(0) @binding(${inputs.length}) var<storage, ${several ? "read_write" : "read"}> scratch: array<f32>;`,
        `@group(0) @binding(${inputs.length + 1}) var<storage, read_write> output0: array<f32>;`,
        "",
        ...activationLines(shader, sizes, true),
        `var<workgroup> gradients: array<f32, ${columns}>;`,
        `var<workgroup> partials: array<f32, ${columns}>;`,
        "",
        `@compute @workgroup_size(${invocations})`,
        `fn main(@builtin(workgroup_id) group: vec3u, ${several ? "@builtin(num_workgroups) groups: vec3u, " : ""}@builtin(local_invocation_index) j: u32) {`,
        `    let b = group.x + group.y * ${grid.stride}u;`,
        `    if (b >= ${batch}u${several ? " || group.z + 1u < groups.z" : ""}) {`,
        "        return;",
        "    }",
        ...(several ? [`    let hi = ${steps}u - (groups.z - 1u) * ${parts.size}u;`, `    let lo = select(hi - ${parts.size}u, 0u, hi <= ${parts.size}u);`] : []),
        `    let k = j % ${units}u;`,
        `    let q = j / ${units}u;`,
        ...columnLines(sizes),
        ...mineOf(sizes).slice(1).flatMap((m) => [`    let k${m} = c${m} % ${units}u;`, `    let q${m} = c${m} / ${units}u;`]),
        ...Array.from({ "length": units }, (_, u) => `    let w${u} = ${transposed === null ? `input0[k * ${columns}u + q * ${units}u + ${u}u]` : `scratch[${transposed}u + (q * ${units}u + ${u}u) * ${units}u + k]`};`),
        ...registers.map((name) => `    var ${name} = 0.0;`),
        "    var ok = false;",
        "    var through = 0.0;",
        "    var carry = 0.0;",
        `    if (j < ${units}u) {`,
        ...(several ? [`        if (hi < ${steps}u) {`, `            through = scratch[${carried}];`, `            carry = scratch[${carried} + ${units}u];`, "        }"] : []),
        ...loadLines(sizes, `${hi} - 1u`, buffers).map((line) => `        ${line}`),
        "    }",
        `    for (var n = 0u; n < ${several ? "hi - lo" : `${steps}u`}; n++) {`,
        `        let read = ${hi} - 1u - n;`,
        `        let t = ${sizes.stepAt("read")};`,
        `        let row = b * ${steps}u + t;`,
        `        if (j < ${units}u) {`,
        "            var dh = gh + through;",
        "            if (n > 0u) {",
        `                dh += ${product};`,
        "            }",
        ...(gru ? [] : ["            let dc = gc + carry;"]),
        "            var ds0 = 0.0;",
        "            var ds1 = 0.0;",
        "            var ds2 = 0.0;",
        "            var ds3 = 0.0;",
        "            if (ok) {",
        ...(gru ? gruLines : lstmLines)(derivatives).map((line) => `    ${line}`),
        "            } else {",
        "                through = dh;",
        ...(gru ? [] : ["                carry = dc;"]),
        "            }",
        ...stores,
        ...shared,
        `            if (read > ${lo}) {`,
        ...loadLines(sizes, "read - 1u", buffers).map((line) => `                ${line}`),
        "            }",
        "        }",
        "        workgroupBarrier();",
        "        if (read > 0u) {",
        ...productLines(sizes, transposed),
        "            workgroupBarrier();",
        "        }",
        "    }",
        ...(several ? [`    if (lo > 0u && j < ${units}u) {`, `        scratch[${carried}] = through + ${product};`, `        scratch[${carried} + ${units}u] = carry;`, "    }"] : []),
        "}"
    ];
    const source = shader.source(lines);
    return partWorkgroups(grid.workgroups, parts).map((workgroups) => ({ source, workgroups, "count": batch, inputs, "result": true, "occupancy": occupancyOf(sizes) }));
}

/**
 * The kernel's passes for an lstmGrad or gruGrad node, and its scratch memory: the gates, then of a
 * sequence in parts what each part leaves the part before it, then where the walk reads it
 * (transposedAt()), the recurrent kernel transposed (which the first pass writes).
 */
export function recurrentGradPasses(node, target) {
    const sizes = recurrentSizes(node, shaderFor(target));
    const { batch, steps, columns, units } = sizes;
    const parts = partsOf(steps, target);
    const transposed = transposedAt(sizes, parts);
    const end = transposed === null ? batch * steps * 4 * units + (parts.count > 1 ? batch * 2 * units : 0) : transposed + columns * units;
    return { "passes": [gatesPass(node, target, transposed), ...walkPasses(node, target)], "scratch": 4 * end };
}
