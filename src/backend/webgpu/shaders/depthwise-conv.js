// The forward and transposed convolutions of a depthwise convolution (conv2d of groups of one
// input channel each: MobileNet's, EfficientNet's, ConvNeXt's; conv2dTranspose of groups of one
// channel on both sides, at a stride of 1), an invocation a result channel and a run of up to 8
// neighbouring positions along a row (RUNS): for each kernel row it reads the inputs under the run
// once, into registers, and the row's taps of its channel, and adds each product to the sums of the
// positions it serves. The direct kernels (conv.js) take an invocation a result, which reads every
// tap's input and weight: of a 7 x 7 kernel, 98 values a result, where this one reads 14 x 7
// inputs and 49 weights for a run of 8 results. Neighbouring invocations take neighbouring
// channels. A run whose columns are all in the image reads them without a test; one at its edge
// tests each, and the padding adds nothing, as in the direct kernels (0 times an infinite weight
// would add NaN). Sums in the order of the kernel's rows, then its columns, as the direct kernels
// add them. It can be finished by the element-wise work that alone reads its result (finish.js).

import { convolutionGeometry } from "../../gpu/geometry.js";
import { perElement, shaderFor, ZERO } from "../wgsl/index.js";
import { finished, productBuffers, storeLine } from "./stored.js";

// The positions of a run: the most of these that divides the row, else the first.
const RUNS = [8, 7, 6, 5, 4];

/** Whether depthwiseConvShader() takes a conv2d, conv2dBias or conv2dTranspose node. */
export function depthwiseConvTakes(node) {
    const [x, kernel] = node.inputs;
    const [, , groupChannels, outChannels] = kernel.shape;
    if (node.attrs.groups <= 1 || groupChannels !== 1) {
        return false;
    }
    if (node.op === "conv2dTranspose") {
        return outChannels === node.attrs.groups && node.attrs.strides.every((stride) => stride === 1);
    }
    return x.shape[3] === node.attrs.groups;
}

/**
 * The shader of a depthwise convolution (depthwiseConvTakes()): { source, workgroups, count }.
 * Of conv2d (and conv2dBias), result channel o reads input channel o / multiplier; of
 * conv2dTranspose, channel c of x and of the result. With `finish` (finish.js), finished by the
 * work it gives, which binds after the convolution's inputs.
 */
export function depthwiseConvShader(node, target, finish = null) {
    const shader = shaderFor(target);
    const finishing = finished(shader, finish);
    const transposed = node.op === "conv2dTranspose";
    const [x, kernel] = node.inputs;
    const { dtype } = node.output;
    const [, inHeight, inWidth, inChannels] = x.shape;
    const [kernelHeight, kernelWidth] = kernel.shape;
    const [batch, outHeight, outWidth, outChannels] = node.output.shape;
    // The geometry of the forward convolution: of the transposed one, its result is the image.
    const { down, across, top, left, tapDown, tapAcross } = convolutionGeometry(node, transposed ? outHeight : inHeight, transposed ? outWidth : inWidth, kernel.shape);
    const run = Math.min(RUNS.find((length) => outWidth % length === 0) ?? RUNS[0], outWidth);
    const runs = Math.ceil(outWidth / run);
    const count = batch * outHeight * runs * outChannels;
    const main = perElement(count, shader.maxWorkgroups, "index");
    const type = shader.computeOf(dtype);
    const zero = ZERO[type];
    const positions = Array.from({ "length": run }, (_, r) => r);
    const taps = Array.from({ "length": kernelWidth }, (_, j) => j);
    // The column of the input that position r of a run reads for tap j, from the run's first
    // (`first`, i32): forward r * across + j * tapAcross, transposed r - j * tapAcross.
    const offset = (r, j) => (transposed ? r - j * tapAcross : r * across + j * tapAcross);
    const offsets = [...new Set(positions.flatMap((r) => taps.map((j) => offset(r, j))))].sort((a, b) => a - b);
    const [lowest, highest] = [offsets[0], offsets.at(-1)];
    const name = (p) => `v${p < 0 ? `m${-p}` : p}`;
    const multiplier = transposed ? 1 : outChannels / inChannels;
    const value = (at) => shader.widen(shader.load(`input0[${at}]`, x.dtype), x.dtype, type);
    const products = (term) => positions.flatMap((r) => taps.map((j) => `            sum${r} += ${term(offset(r, j), j)};`));
    const lines = [
        ...productBuffers(shader, node, finishing),
        "",
        ...main.lines,
        `    let o = index % ${outChannels}u;`,
        `    let w0 = ((index / ${outChannels}u) % ${runs}u) * ${run}u;`,
        `    let h = (index / ${outChannels * runs}u) % ${outHeight}u;`,
        `    let b = index / ${outChannels * runs * outHeight}u;`,
        `    let c = ${multiplier === 1 ? "o" : `o / ${multiplier}u`};`,
        `    let first = ${transposed ? `i32(w0) + ${left}` : `i32(w0 * ${across}u) - ${left}`};`,
        `    let inside = first + ${lowest} >= 0 && first + ${highest} < ${inWidth};`,
        ...positions.map((r) => `    var sum${r} = ${zero};`),
        `    for (var i = 0u; i < ${kernelHeight}u; i++) {`,
        `        let ih = ${transposed ? `i32(h) + ${top} - i32(i * ${tapDown}u)` : `i32(h * ${down}u + i * ${tapDown}u) - ${top}`};`,
        `        if (ih < 0 || ih >= ${inHeight}) {`,
        "            continue;",
        "        }",
        `        let base = (b * ${inHeight}u + u32(ih)) * ${inWidth}u;`,
        `        let tap = i * ${kernelWidth * outChannels}u + o;`,
        ...taps.map((j) => `        let k${j} = ${shader.widen(shader.load(`input1[tap + ${j * outChannels}u]`, kernel.dtype), kernel.dtype, type)};`),
        "        if (inside) {",
        `            let start = (base + u32(first + ${lowest})) * ${inChannels}u + c;`,
        ...offsets.map((p) => `            let ${name(p)} = ${value(`start + ${(p - lowest) * inChannels}u`)};`),
        ...products((p, j) => `${name(p)} * k${j}`),
        "        } else {",
        ...offsets.flatMap((p) => [
            `            let at${name(p)} = first + ${p};`,
            `            let in${name(p)} = at${name(p)} >= 0 && at${name(p)} < ${inWidth};`,
            `            let ${name(p)} = ${value(`(base + select(0u, u32(at${name(p)}), in${name(p)})) * ${inChannels}u + c`)};`
        ]),
        ...products((p, j) => `select(${zero}, ${name(p)} * k${j}, in${name(p)})`),
        "        }",
        "    }",
        `    let at = ((b * ${outHeight}u + h) * ${outWidth}u + w0) * ${outChannels}u + o;`,
        ...positions.flatMap((r) => {
            const store = storeLine(shader, node, `at + ${r * outChannels}u`, `sum${r}`, "o", finishing);
            return outWidth % run === 0 ? [`    ${store}`] : [`    if (w0 + ${r}u < ${outWidth}u) {`, `        ${store}`, "    }"];
        }),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}
