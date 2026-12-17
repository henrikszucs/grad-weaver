// conv2dTranspose of strides above 1 on the GPU's matrix units, by phases, as the tiled kernel of
// float32 takes it (../../webgpu/shaders/conv-phases.js): the result's rows h of one remainder of
// (h + top) / down and columns of one of (w + left) / across are a phase, which gets from the
// gradient through the taps i = r, r + down, ... alone (j likewise): a product of its own, where
// conv-matrices.js's reads every tap for every position and finds three in four zeros at a
// stride of 2 (ResNet-50's six strided gradients of images: 1.51 ms on "cuda", PyTorch's 0.73).
// The phases go in one dispatch, the workgroups' z their number: each its rows, its sum (its taps
// times the out channels; a phase without taps sums nothing and writes zeros) and the result's rows
// it writes (resultsOf()'s `rows`), the template's matrices of sums as they are. Of one group and
// no dilations; the channels multiples of 8, as conv-matrices.js's.

import { convolutionGeometry } from "../../gpu/geometry.js";
import { matricesPass, tileOf } from "./matrix-template.js";

// The phases along an axis of `size` results, the convolution's stride `step`, padding `before`
// and a kernel of `taps`: for each remainder r, the first result of the phase, how many it has,
// its taps (r, r + step, ...) and the gradient's position its first result reads with its first
// tap, (first + before - r) / step.
function phasesAlong(size, step, before, taps) {
    return Array.from({ "length": step }, (_, r) => {
        const first = (((r - before) % step) + step) % step;
        return { r, first, "count": first < size ? Math.ceil((size - first) / step) : 0, "taps": r < taps ? Math.ceil((taps - r) / step) : 0, "base": (first + before - r) / step };
    });
}

/** True if the phases take a conv2dTranspose node that conv-matrices.js takes: a stride above 1, no dilations. */
export const convPhasesMatricesTake = (node) => node.op === "conv2dTranspose" && node.attrs.strides.some((step) => step > 1) && node.attrs.dilations.every((step) => step === 1);

// A WGSL function of a phase's number p, `name(p)`, giving each phase's value of `values`.
function perPhase(name, values) {
    const picked = values.slice(1).reduce((chosen, value, k) => `select(${chosen}, ${value}u, p == ${k + 1}u)`, `${values[0]}u`);
    return `fn ${name}(p: u32) -> u32 { return ${values.every((value) => value === values[0]) ? `${values[0]}u` : picked}; }`;
}

/** The pass of a conv2dTranspose node of a stride above 1 (see the file's comment). */
export function convPhasesMatricesPass(node, target, pipelined) {
    const [x, kernel] = node.inputs;
    const [batch, inHeight, inWidth, outChannels] = x.shape;
    const [kernelHeight, kernelWidth, channels] = kernel.shape;
    const [, height, width] = node.output.shape;
    const { down, across, top, left } = convolutionGeometry(node, height, width, kernel.shape);
    const along = [phasesAlong(height, down, top, kernelHeight), phasesAlong(width, across, left, kernelWidth)];
    const phases = along[0].flatMap((row) => along[1].map((column) => ({ row, column }))).filter(({ row, column }) => row.count > 0 && column.count > 0);
    const N = channels;
    const sums = phases.map(({ row, column }) => row.taps * column.taps * outChannels);
    const M = Math.max(...phases.map(({ row, column }) => batch * row.count * column.count));
    const K = Math.max(...sums);
    const helpers = [
        perPhase("phaseRows", phases.map(({ row }) => row.count)),
        perPhase("phaseColumns", phases.map(({ column }) => column.count)),
        perPhase("phaseSum", sums),
        perPhase("phaseColumnTaps", phases.map(({ column }) => column.taps)),
        perPhase("firstRow", phases.map(({ row }) => row.first)),
        perPhase("firstColumn", phases.map(({ column }) => column.first)),
        perPhase("baseRow", phases.map(({ row }) => row.base)),
        perPhase("baseColumn", phases.map(({ column }) => column.base)),
        perPhase("tapRow", phases.map(({ row }) => row.r)),
        perPhase("tapColumn", phases.map(({ column }) => column.r)),
        // Position m of phase p: (b, qh, qw), at h = first + qh * down, w likewise.
        "fn phasePosition(p: u32, m: u32) -> vec3<u32> {",
        "    let columns = phaseColumns(p);",
        "    return vec3<u32>(m / (phaseRows(p) * columns), (m / columns) % phaseRows(p), m % columns);",
        "}",
        // The gradient's 8 out channels of chunk kk (th, tw, o) of the sum at position q, which the
        // tap i = r + th * down reads at oh = base + qh - th; zeros past the phase and the image.
        "fn phasePatch(p: u32, q: vec3<u32>, m: u32, kk: u32) -> vec4<u32> {",
        `    if (m >= ${batch}u * phaseRows(p) * phaseColumns(p) || kk >= phaseSum(p)) { return vec4<u32>(0u); }`,
        `    let o = kk % ${outChannels}u;`,
        `    let tw = (kk / ${outChannels}u) % phaseColumnTaps(p);`,
        `    let th = kk / (${outChannels}u * phaseColumnTaps(p));`,
        "    let oh = i32(baseRow(p) + q.y) - i32(th);",
        "    let ow = i32(baseColumn(p) + q.z) - i32(tw);",
        `    if (oh < 0 || oh >= ${inHeight} || ow < 0 || ow >= ${inWidth}) { return vec4<u32>(0u); }`,
        `    return input0[(((q.x * ${inHeight}u + u32(oh)) * ${inWidth}u + u32(ow)) * ${outChannels}u + o) / 8u];`,
        "}",
        // The kernel's 8 out channels of chunk kk of the sum for in channel c: tap (r + th * down, ...).
        "fn phaseTap(p: u32, c: u32, kk: u32) -> vec4<u32> {",
        `    if (c >= ${N}u || kk >= phaseSum(p)) { return vec4<u32>(0u); }`,
        `    let tw = (kk / ${outChannels}u) % phaseColumnTaps(p);`,
        `    let th = kk / (${outChannels}u * phaseColumnTaps(p));`,
        `    let i = tapRow(p) + th * ${down}u;`,
        `    let j = tapColumn(p) + tw * ${across}u;`,
        `    return input1[((i * ${kernelWidth}u + j) * ${channels}u + c) * ${outChannels / 8}u + (kk % ${outChannels}u) / 8u];`,
        "}"
    ];
    const image = {
        ...tileOf("a", false, N),
        "binding": "vec4<u32>",
        helpers,
        "places": (l) => [`    let aM${l} = row0 + aLine${l};`, `    let aQ${l} = phasePosition(product, aM${l});`],
        "fetch": (l, k) => ({ "inside": "true", "value": `phasePatch(product, aQ${l}, aM${l}, ${k} + aVector${l} * 8u)` })
    };
    const taps = {
        ...tileOf("b", false, N),
        "binding": "vec4<u32>",
        "helpers": [],
        "places": (l) => [`    let bC${l} = col0 + bLine${l};`],
        "fetch": (l, k) => ({ "inside": "true", "value": `phaseTap(product, bC${l}, ${k} + bVector${l} * 8u)` })
    };
    // Row m of phase p is the result's row (b, first + qh * down, first + qw * across).
    const rows = {
        "index": (row) => `((phasePosition(product, ${row}).x * ${height}u + firstRow(product) + phasePosition(product, ${row}).y * ${down}u) * ${width}u + firstColumn(product) + phasePosition(product, ${row}).z * ${across}u)`,
        "inside": (row) => `${row} < ${batch}u * phaseRows(product) * phaseColumns(product)`
    };
    return matricesPass(target, { "dtype": node.output.dtype, M, N, K, "count": phases.length, "operands": [image, taps], "byRows": M < N, pipelined, "kEnd": "phaseSum(product)", rows });
}
