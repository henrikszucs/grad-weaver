// The kernel gradient of a depthwise convolution (conv2dKernelGradient where each group has one
// input channel: MobileNet's, EfficientNet's, ConvNeXt's), in two passes. In the first, a
// workgroup takes a block of neighbouring output channels and a chunk of the positions (of every
// result of the batch), each invocation one channel and one lane of the chunk, every lanes-th
// position: it reads the position's gradient once and adds its product with the input under each
// tap to a sum of its own, held in registers (the taps' loop is unrolled), and stores those sums,
// its partial sums. Neighbouring invocations read neighbouring channels. In the second, an
// invocation per kernel element adds its partial sums up in the order of the chunks and lanes, so
// that the results are the same from run to run. The direct kernel gave each kernel element one
// workgroup, which read the batch a position at a time, a channel at a time, far apart in memory:
// 78% of ConvNeXt-Tiny's training step on "cuda" (docs/plans/done/2026-12-21-zoo-gaps-and-float32.md).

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

/** Whether depthwiseKernelGradientPasses() takes a conv2dKernelGradient node. */
export function depthwiseTakes(node) {
    const [kernelHeight, kernelWidth, groupChannels] = node.output.shape;
    return node.attrs.groups > 1 && groupChannels === 1 && kernelHeight * kernelWidth <= MOST_TAPS;
}

// How the positions are divided: { columns, lanes, blocks, chunks, length }, the channels of a
// block and the lanes of a workgroup, the blocks of channels, the chunks of positions and the
// positions of a chunk.
function divisionOf(outChannels, positions, workgroups) {
    const columns = Math.min(COLUMNS, outChannels);
    const lanes = Math.floor(INVOCATIONS / columns);
    const blocks = Math.ceil(outChannels / columns);
    const most = Math.max(1, Math.floor(positions / (lanes * SHORTEST)));
    const length = Math.ceil(positions / Math.min(most, Math.max(1, Math.ceil(workgroups / blocks))));
    return { columns, lanes, blocks, "chunks": Math.ceil(positions / length), length };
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
    const positions = batch * outHeight * outWidth;
    const { columns, lanes, blocks, chunks, length } = divisionOf(outChannels, positions, WORKGROUP_FACTOR * (target.splitWorkgroups ?? shader.parallelWorkgroups));
    const type = shader.computeOf(dtype);
    const groups = blocks * chunks;
    const gridX = Math.max(1, Math.min(groups, shader.maxWorkgroups));
    const rows = Array.from({ "length": kernelHeight }, (_, i) => i);
    const cols = Array.from({ "length": kernelWidth }, (_, j) => j);
    const tap = (i, j) => i * kernelWidth + j;
    const scratch = `@group(0) @binding(2) var<storage, read_write> scratch: array<${type}>;`;
    const partial = [
        `@group(0) @binding(0) var<storage, read> input0: array<${shader.layout(x.dtype).storage}>;`,
        `@group(0) @binding(1) var<storage, read> input1: array<${shader.layout(gradient.dtype).storage}>;`,
        scratch,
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
        `    let c = o / ${multiplier}u;`,
        ...rows.flatMap((i) => cols.map((j) => `    var sum${tap(i, j)} = ${ZERO[type]};`)),
        `    let end = min((k + 1u) * ${length}u, ${positions}u);`,
        `    for (var p = k * ${length}u + lane; p < end; p += ${lanes}u) {`,
        `        let ow = p % ${outWidth}u;`,
        `        let oh = (p / ${outWidth}u) % ${outHeight}u;`,
        `        let b = p / ${outWidth * outHeight}u;`,
        `        let stored = ${shader.load(`input1[p * ${outChannels}u + o]`, gradient.dtype)};`,
        `        let g = ${shader.widen("stored", gradient.dtype, type)};`,
        ...rows.map((i) => `        let ih${i} = i32(oh * ${down}u + ${i * tapDown}u) - ${top};`),
        ...cols.map((j) => `        let iw${j} = i32(ow * ${across}u + ${j * tapAcross}u) - ${left};`),
        ...rows.flatMap((i) => [
            `        if (ih${i} >= 0 && ih${i} < ${height}) {`,
            `            let row${i} = (b * ${height}u + u32(ih${i})) * ${width}u;`,
            ...cols.flatMap((j) => [
                `            if (iw${j} >= 0 && iw${j} < ${width}) {`,
                `                let a = ${shader.load(`input0[(row${i} + u32(iw${j})) * ${inChannels}u + c]`, x.dtype)};`,
                `                sum${tap(i, j)} += ${shader.widen("a", x.dtype, type)} * g;`,
                "            }"
            ]),
            "        }"
        ]),
        "    }",
        `    let at = (k * ${lanes}u + lane) * ${taps * outChannels}u + o;`,
        ...rows.flatMap((i) => cols.map((j) => `    scratch[at + ${tap(i, j) * outChannels}u] = sum${tap(i, j)};`)),
        "}"
    ];
    const results = taps * outChannels;
    const main = perElement(results, shader.maxWorkgroups, "e", usesOf(["scratch", "output0"]));
    const combined = [
        `@group(0) @binding(0) var<storage, read_write> scratch: array<${type}>;`,
        `@group(0) @binding(1) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`,
        "",
        ...main.lines,
        `    var sum = ${ZERO[type]};`,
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
