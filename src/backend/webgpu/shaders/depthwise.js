// The kernel gradient of a depthwise convolution (conv2dKernelGradient where each group has one
// input channel: MobileNet's, EfficientNet's, ConvNeXt's), in two passes. In the first, a
// workgroup takes a block of neighbouring output channels and a chunk of the runs of positions (a
// run: up to 8 neighbouring positions along a row of a result of the batch, RUNS), each
// invocation one channel and one lane of the chunk, every lanes-th run: it reads the run's
// gradients once, then for each kernel row the inputs under the run once, into registers, and adds
// each product to its tap's sum, held in registers (the kernel's rows and columns unrolled), and
// stores those sums, its partial sums. A run whose columns are all in the image reads them without
// a test; one at its edge tests each, and the padding adds nothing (0 times an infinite gradient
// would add NaN), nor do positions past the row's end where the runs do not divide it. Indices are
// i32 where every buffer holds fewer than 2^31 values, so that "cuda" folds the constant added to
// one into the addresses (ptx/memory.js): ConvNeXt-Tiny's kernel gradients took 5.2 ms a step
// there, 6.2 with u32 indices (2026-12-27).
// Neighbouring invocations read neighbouring channels. In the second, an invocation per kernel
// element adds its partial sums up in the order of the chunks and lanes, so that the results are
// the same from run to run. An invocation a position read every tap's input: of a 7 x 7 kernel 50
// values a position, where a run of 8 reads 8 + 7 x 14 (2026-12-27). The direct kernel gave each
// kernel element one workgroup, which read the batch a position at a time, a channel at a time, far
// apart in memory: 78% of ConvNeXt-Tiny's training step on "cuda"
// (docs/plans/done/2026-12-21-zoo-gaps-and-float32.md).

import { convolutionGeometry } from "../../gpu/geometry.js";
import { BYTES, perElement, shaderFor, usesOf, ZERO } from "../wgsl/index.js";

// The channels of a block, at most, and the invocations of a workgroup.
const COLUMNS = 32;
const INVOCATIONS = 64;
// The workgroups to aim for, as a multiple of the device's parallelWorkgroups (as the split
// convolutions'); the positions a lane takes at least.
const WORKGROUP_FACTOR = 4;
const SHORTEST = 32;
// More taps than this, and the sums would not fit registers: the direct kernel takes those.
const MOST_TAPS = 64;
// The positions of a run: the most of these that divides the row, else the first.
const RUNS = [8, 7, 6, 5, 4];

/** Whether depthwiseKernelGradientPasses() takes a conv2dKernelGradient node. */
export function depthwiseTakes(node) {
    const [kernelHeight, kernelWidth, groupChannels] = node.output.shape;
    return node.attrs.groups > 1 && groupChannels === 1 && kernelHeight * kernelWidth <= MOST_TAPS;
}

// How the runs are divided: { columns, lanes, blocks, chunks, length }, the channels of a block
// and the lanes of a workgroup, the blocks of channels, the chunks of runs and the runs of a chunk.
function divisionOf(outChannels, runs, workgroups, shortest) {
    const columns = Math.min(COLUMNS, outChannels);
    const lanes = Math.floor(INVOCATIONS / columns);
    const blocks = Math.ceil(outChannels / columns);
    const most = Math.max(1, Math.floor(runs / (lanes * shortest)));
    const length = Math.ceil(runs / Math.min(most, Math.max(1, Math.ceil(workgroups / blocks))));
    return { columns, lanes, blocks, "chunks": Math.ceil(runs / length), length };
}

/**
 * conv2dKernelGradient of a depthwise convolution (depthwiseTakes()), in two passes: { passes,
 * scratch }. The first binds the input and the result's gradient, then the scratch memory (the
 * partial sums, in the type the result is calculated in); the second the scratch memory, then the
 * result.
 */
export function depthwiseKernelGradientPasses(node, target) {
    const shader = shaderFor(target);
    const [x, gradient] = node.inputs;
    const { dtype } = node.output;
    const [batch, height, width, inChannels] = x.shape;
    const [, outHeight, outWidth, outChannels] = gradient.shape;
    const [kernelHeight, kernelWidth] = node.output.shape;
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, height, width, node.attrs.size);
    const multiplier = outChannels / node.attrs.groups;
    const taps = kernelHeight * kernelWidth;
    const run = Math.min(RUNS.find((size) => outWidth % size === 0) ?? RUNS[0], outWidth);
    const perRow = Math.ceil(outWidth / run);
    const units = batch * outHeight * perRow;
    const workgroups = WORKGROUP_FACTOR * (target.splitWorkgroups ?? shader.parallelWorkgroups);
    const { columns, lanes, blocks, chunks, length } = divisionOf(outChannels, units, workgroups, Math.ceil(SHORTEST / run));
    const type = shader.computeOf(dtype);
    const zero = ZERO[type];
    const groups = blocks * chunks;
    const gridX = Math.max(1, Math.min(groups, shader.maxWorkgroups));
    const rows = Array.from({ "length": kernelHeight }, (_, i) => i);
    const cols = Array.from({ "length": kernelWidth }, (_, j) => j);
    const positions = Array.from({ "length": run }, (_, r) => r);
    const tap = (i, j) => i * kernelWidth + j;
    // The column of the input that position r of a run reads for tap j, from the run's first.
    const offset = (r, j) => r * across + j * tapAcross;
    const offsets = [...new Set(positions.flatMap((r) => cols.map((j) => offset(r, j))))].sort((a, b) => a - b);
    const [lowest, highest] = [offsets[0], offsets.at(-1)];
    const whole = outWidth % run === 0;
    // The type of the indices, and an index of it from a u32 expression.
    const signed = Math.max(batch * height * width * inChannels, batch * outHeight * outWidth * outChannels, chunks * lanes * taps * outChannels) < 2 ** 31;
    const [unit, index] = signed ? ["", (at) => `i32(${at})`] : ["u", (at) => at];
    const value = (at) => shader.widen(shader.load(`input0[${at}]`, x.dtype), x.dtype, type);
    // A kernel row's products, each added to its tap's sum where its tests (`tests(p, r)`, the
    // conditions joined by &&, or none) hold: floats multiply and add in one step, fma(), as the
    // products' template has them (a compiler that keeps every float operation as written, as
    // "vulkan"'s asks for, would not fuse them).
    const float = type === "f32" || type === "f64";
    const products = (i, tests) => positions.flatMap((r) => cols.map((j) => {
        const [sum, a, b] = [`sum${tap(i, j)}`, `v${offset(r, j)}`, `g${r}`];
        const next = float ? `fma(${a}, ${b}, ${sum})` : `${sum} + ${a} * ${b}`;
        const test = tests(offset(r, j), r).join(" && ");
        return `                ${sum} = ${test === "" ? next : `select(${sum}, ${next}, ${test})`};`;
    }));
    // Whether position r of a run is in the row (the first always is).
    const kept = (r) => (whole || r === 0 ? [] : [`kept${r}`]);
    const partial = [
        `@group(0) @binding(0) var<storage, read> input0: array<${shader.layout(x.dtype).storage}>;`,
        `@group(0) @binding(1) var<storage, read> input1: array<${shader.layout(gradient.dtype).storage}>;`,
        `@group(0) @binding(2) var<storage, read_write> scratch: array<${type}>;`,
        "",
        `@compute @workgroup_size(${columns * lanes})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        `    let w = group.x + group.y * ${gridX}u;`,
        `    let o = (w % ${blocks}u) * ${columns}u + local.x % ${columns}u;`,
        `    let lane = local.x / ${columns}u;`,
        `    let k = w / ${blocks}u;`,
        `    if (w >= ${groups}u || o >= ${outChannels}u) {`,
        "        return;",
        "    }",
        `    let c = ${multiplier === 1 ? "o" : `o / ${multiplier}u`};`,
        ...rows.flatMap((i) => cols.map((j) => `    var sum${tap(i, j)} = ${zero};`)),
        `    let end = min((k + 1u) * ${length}u, ${units}u);`,
        `    for (var q = k * ${length}u + lane; q < end; q += ${lanes}u) {`,
        `        let w0 = (q % ${perRow}u) * ${run}u;`,
        `        let oh = (q / ${perRow}u) % ${outHeight}u;`,
        `        let b = q / ${perRow * outHeight}u;`,
        `        let gat = ${index(`((b * ${outHeight}u + oh) * ${outWidth}u + w0) * ${outChannels}u + o`)};`,
        ...positions.flatMap((r) => {
            const read = (at) => `        let g${r} = ${shader.widen(shader.load(`input1[${at}]`, gradient.dtype), gradient.dtype, type)};`;
            return kept(r).length === 0 ? [read(`gat + ${r * outChannels}${unit}`)] : [`        let kept${r} = w0 + ${r}u < ${outWidth}u;`, read(`select(gat, gat + ${r * outChannels}${unit}, kept${r})`)];
        }),
        `        let first = i32(w0 * ${across}u) - ${left};`,
        `        let inside = first + ${lowest} >= 0 && first + ${highest} < ${width};`,
        ...rows.flatMap((i) => [
            `        let ih${i} = i32(oh * ${down}u + ${i * tapDown}u) - ${top};`,
            `        if (ih${i} >= 0 && ih${i} < ${height}) {`,
            `            let base = (b * ${height}u + u32(ih${i})) * ${width}u;`,
            "            if (inside) {",
            `                let start = ${index(`(base + u32(first + ${lowest})) * ${inChannels}u + c`)};`,
            ...offsets.map((p) => `                let v${p} = ${value(`start + ${(p - lowest) * inChannels}${unit}`)};`),
            ...products(i, (p, r) => kept(r)),
            "            } else {",
            ...offsets.flatMap((p) => [
                `                let in${p} = first + ${p} >= 0 && first + ${p} < ${width};`,
                `                let v${p} = ${value(`(base + select(0u, u32(first + ${p}), in${p})) * ${inChannels}u + c`)};`
            ]),
            ...products(i, (p, r) => [`in${p}`, ...kept(r)]),
            "            }",
            "        }"
        ]),
        "    }",
        `    let place = ${index(`(k * ${lanes}u + lane) * ${taps * outChannels}u + o`)};`,
        ...rows.flatMap((i) => cols.map((j) => `    scratch[place + ${tap(i, j) * outChannels}${unit}] = sum${tap(i, j)};`)),
        "}"
    ];
    const results = taps * outChannels;
    const main = perElement(results, shader.maxWorkgroups, "e", usesOf(["scratch", "output0"]));
    const combined = [
        `@group(0) @binding(0) var<storage, read_write> scratch: array<${type}>;`,
        `@group(0) @binding(1) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`,
        "",
        ...main.lines,
        `    var sum = ${zero};`,
        `    for (var s = 0u; s < ${chunks * lanes}u; s++) {`,
        `        sum += scratch[s * ${results}u + e];`,
        "    }",
        `    output0[e] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return {
        "passes": [
            { "source": shader.source(partial), "workgroups": [gridX, Math.ceil(groups / gridX), 1], "count": groups * columns * lanes, "result": false },
            { "source": shader.source(combined), "workgroups": main.workgroups, "count": results, "inputs": [] }
        ],
        "scratch": BYTES[type] * chunks * lanes * results
    };
}
