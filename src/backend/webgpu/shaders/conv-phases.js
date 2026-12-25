// conv2dTranspose of strides above 1, the gradient of a strided convolution with respect to its
// image, as a tiled product (tiled.js) for each phase of the result: the rows h of one remainder
// of (h + top) / down and the columns of one of (w + left) / across. A result element gets from
// the convolution's result only through the taps i with h + top - i a multiple of the stride,
// which are the same for every element of a phase: i = remainder, remainder + down, ... The
// product of conv-tiled.js reads every tap for every element and finds most of them between the
// strided positions, zeros (three quarters at a stride of 2); a phase's product reads its own taps
// alone, ceil((kernel - remainder) / stride) of them along an axis, and so does the work that
// counts and no more. A phase without taps (a 1 x 1 kernel's rows between the strides) is zeros,
// which a pass of its own writes. Each phase's product runs in one pass, or split where its sums
// are long (split-product.js); every pass binds the scratch memory of a split, so that all have
// the same bindings. Of one group and without dilations, as the tiled kernels.

import { convolutionGeometry } from "../../gpu/geometry.js";
import { perElement, shaderFor, ZERO } from "../wgsl/index.js";
import { paidSplit } from "./products.js";
import { splitBuffers, splitProduct } from "./split-product.js";

/** True if the phases' kernel takes a conv2dTranspose node: a stride above 1, no dilations. */
export function convPhasesTake(node) {
    const { groups, strides, dilations } = node.attrs;
    return groups === 1 && dilations.every((step) => step === 1) && strides.some((step) => step > 1);
}

// The phases along an axis of `size` results, the convolution's stride `step`, padding `before`
// and a kernel of `taps`: for each remainder r, the first result of the phase (`first`), how many
// results it has (`count`), its taps (`taps`: r, r + step, ...) and the convolution's result
// that its first result reads with its first tap (`base`: (first + before - r) / step).
export function phasesAlong(size, step, before, taps) {
    return Array.from({ "length": step }, (_, r) => {
        const first = (((r - before) % step) + step) % step;
        return {
            r,
            first,
            "count": first < size ? Math.ceil((size - first) / step) : 0,
            "taps": r < taps ? Math.ceil((taps - r) / step) : 0,
            "base": (first + before - r) / step
        };
    });
}

/** conv2dTranspose of a stride above 1, a product a phase (above): { passes, scratch }. */
export function convPhasesPasses(node, target) {
    const shader = shaderFor(target);
    const [x, kernel] = node.inputs;
    const { dtype } = node.output;
    const [batch, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [, height, width] = node.output.shape;
    const { down, across, top, left } = convolutionGeometry(node, height, width, kernel.shape);
    const type = shader.computeOf(dtype);
    const inputs = node.inputs.map((input) => input.dtype);
    const rows = phasesAlong(height, down, top, kernelHeight);
    const columns = phasesAlong(width, across, left, kernelWidth);
    const N = channels;
    const passes = [];
    let scratch = 4;
    for (const row of rows) {
        for (const column of columns) {
            if (row.count === 0 || column.count === 0 || row.taps === 0 || column.taps === 0) {
                continue;
            }
            const M = batch * row.count * column.count;
            const K = row.taps * column.taps * outChannels;
            // m: (b, qh, qw), the phase's result at h = first + qh * down; k: (th, tw, o), the tap
            // i = r + th * down, which reads the convolution's result at oh = base + qh - th.
            const position = [
                `let qw = m % ${column.count}u;`,
                `let qh = (m / ${column.count}u) % ${row.count}u;`,
                `let b = m / ${row.count * column.count}u;`
            ];
            const tap = [
                `let o = k % ${outChannels}u;`,
                `let tw = (k / ${outChannels}u) % ${column.taps}u;`,
                `let th = k / ${outChannels * column.taps}u;`
            ];
            const product = {
                M,
                N,
                K,
                type,
                "loadA": [
                    ...position,
                    ...tap,
                    `let oh = ${row.base}i + i32(qh) - i32(th);`,
                    `let ow = ${column.base}i + i32(qw) - i32(tw);`,
                    `if (oh < 0 || oh >= ${inHeight} || ow < 0 || ow >= ${inWidth}) {`,
                    `    return ${ZERO[type]};`,
                    "}",
                    `let value = ${shader.load(`input0[((b * ${inHeight}u + u32(oh)) * ${inWidth}u + u32(ow)) * ${outChannels}u + o]`, x.dtype)};`,
                    `return ${shader.widen("value", x.dtype, type)};`
                ],
                "aAlongK": true,
                // k: (th, tw, o); n: c, of the kernel [i, j, c, o].
                "loadB": [
                    ...tap,
                    `let i = ${row.r}u + th * ${down}u;`,
                    `let j = ${column.r}u + tw * ${across}u;`,
                    `let value = ${shader.load(`input1[((i * ${kernelWidth}u + j) * ${channels}u + n) * ${outChannels}u + o]`, kernel.dtype)};`,
                    `return ${shader.widen("value", kernel.dtype, type)};`
                ],
                "bAlongN": false,
                "parallelWorkgroups": shader.parallelWorkgroups,
                "smallBlockWorkgroups": target.smallBlockWorkgroups,
                "largestBlock": target.largestBlock,
                ...(paidSplit(M, N, K, 1, target) ?? { "chunks": 1 })
            };
            const store = [
                ...position,
                `let h = ${row.first}u + qh * ${down}u;`,
                `let w = ${column.first}u + qw * ${across}u;`,
                `output0[((b * ${height}u + h) * ${width}u + w) * ${N}u + n] = ${shader.store(shader.round("sum", dtype), dtype)};`
            ];
            const split = splitProduct(shader, inputs, dtype, product, store);
            passes.push(...split.passes);
            scratch = Math.max(scratch, split.scratch);
        }
    }
    const empty = (phases) => phases.filter((phase) => phase.count > 0 && phase.taps === 0).map((phase) => phase.r);
    const [emptyRows, emptyColumns] = [empty(rows), empty(columns)];
    if (emptyRows.length + emptyColumns.length > 0) {
        passes.push(zerosPass(shader, inputs, dtype, type, node.output.shape, { down, across, top, left, emptyRows, emptyColumns }));
    }
    return { passes, scratch };
}

// The pass that writes zeros where a phase has no taps: an invocation per result element.
function zerosPass(shader, inputs, dtype, type, [batch, height, width, channels], { down, across, top, left, emptyRows, emptyColumns }) {
    const count = batch * height * width * channels;
    const { declarations, uses } = splitBuffers(shader, inputs, dtype, type);
    const main = perElement(count, shader.maxWorkgroups, "e", uses);
    const among = (value, remainders) => (remainders.length === 0 ? "false" : remainders.map((r) => `${value} == ${r}u`).join(" || "));
    const lines = [
        ...declarations,
        "",
        ...main.lines,
        `    let w = (e / ${channels}u) % ${width}u;`,
        `    let h = (e / ${channels * width}u) % ${height}u;`,
        `    let rowPhase = (h + ${top}u) % ${down}u;`,
        `    let columnPhase = (w + ${left}u) % ${across}u;`,
        `    if (${among("rowPhase", emptyRows)} || ${among("columnPhase", emptyColumns)}) {`,
        `        output0[e] = ${shader.store(shader.round(ZERO[type], dtype), dtype)};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}
