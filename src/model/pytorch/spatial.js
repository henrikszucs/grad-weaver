// The Python expressions of the ops over the windows of sequences, images and volumes (see
// ops.js, whose OPS holds them): the convolutions, padded first; their transposes, cut or padded
// to their size; pooling, over windows unfolded from x padded as GradWeaver pads it; and
// resample, with GradWeaver's own table of taps, kept as buffers (F.interpolate has other
// numbers for bicubic, and no Lanczos).

import { castValues, getDType } from "../../core/dtype/index.js";
import { normalizeAxis } from "../../core/graph/shape.js";
import { lowestOf, windowAxes } from "../../ops/definitions/composite/pool-windows.js";
import { spatialAxes } from "../../ops/definitions/conv-shapes.js";
import { methodOf, tapsOfNode } from "../../ops/definitions/resample-taps.js";
import { torchDType } from "./dtypes.js";
import { literal } from "./names.js";

const tuple = (items) => (items.length === 1 ? `(${items[0]},)` : `(${items.join(", ")})`);
const result = (node) => node.outputs[0].dtype;

// The arguments of the helpers _conv2d, _conv3d and their transposes after their inputs: the
// strides, `pads` ([before, after] along each axis), the dilations and the groups.
const convolutionArguments = (node, pads) => [node.attrs.strides, pads, node.attrs.dilations].map(tuple).concat(node.attrs.groups).join(", ");

// A convolution of `rank` spatial axes (conv2d, conv3d), padded first.
function convolution(helper, rank) {
    return (node, ctx) => {
        const [x, kernel] = node.inputs;
        const pads = spatialAxes(x.shape.slice(1, rank + 1), kernel.shape, node.attrs).flatMap(({ before, after }) => [before, after]);
        return `${ctx.helper(helper)}(${ctx.tensor(x, result(node))}, ${ctx.tensor(kernel, result(node))}, ${convolutionArguments(node, pads)})`;
    };
}

// The full transposed convolution, then cut to the size of the convolution's input (or padded
// with zeros where the convolution did not reach its last rows).
function transposedConvolution(helper) {
    return (node, ctx) => {
        const [x, kernel] = node.inputs;
        const pads = spatialAxes(node.attrs.size, kernel.shape, node.attrs).flatMap(({ before }, index) => {
            const full = (x.shape[index + 1] - 1) * node.attrs.strides[index] + (kernel.shape[index] - 1) * node.attrs.dilations[index] + 1;
            return [-before, node.attrs.size[index] - (full - before)];
        });
        return `${ctx.helper(helper)}(${ctx.tensor(x, result(node))}, ${ctx.tensor(kernel, result(node))}, ${convolutionArguments(node, pads)})`;
    };
}

// The arguments of the pooling helpers after x: the window, the strides and the padding before
// and after each spatial axis.
function poolArguments(node) {
    const { window, strides, padding } = node.attrs;
    const steps = strides ?? window;
    const pads = windowAxes(node.inputs[0].shape, window, steps, padding).flatMap(({ before, after }) => [before, after]);
    return [window, steps, pads].map(tuple).join(", ");
}

// resample: nearest picks its positions (torch.index_select); the others weigh them (_resample),
// a row's slots after its last taking its first position with weight 0.
function resample(node, ctx) {
    const x = node.inputs[0];
    const dtype = result(node);
    const { count, taps, indices, weights } = tapsOfNode(x.shape, node.attrs, dtype);
    const axis = normalizeAxis(node.attrs.axis, x.shape.length);
    const positions = Int32Array.from(indices, (j, k) => (j >= 0 ? j : Math.max(indices[k - (k % taps)], 0)));
    if (methodOf(node.attrs.method) === "nearest" && !node.attrs.transposed) {
        return `torch.index_select(${ctx.ref(x)}, ${axis}, ${ctx.constant(positions.filter((_, k) => k % taps === 0), [count], "int32")})`;
    }
    const weighed = castValues(Float64Array.from(weights, (w, k) => (indices[k] >= 0 ? w : 0)), dtype);
    return `${ctx.helper("_resample")}(${ctx.tensor(x, dtype)}, ${axis}, ${ctx.constant(positions, [count, taps], "int32")}, ${ctx.constant(weighed, [count, taps], dtype)})`;
}

export const SPATIAL_OPS = {
    resample,
    "conv2d": convolution("_conv2d", 2),
    "conv2dTranspose": transposedConvolution("_conv2d_transpose"),
    "conv3d": convolution("_conv3d", 3),
    "conv3dTranspose": transposedConvolution("_conv3d_transpose"),
    // Padded with the dtype's lowest value as GradWeaver holds it (-448 in fp8_e4m3, which has
    // no infinities). The mean in float32 (float64 for float64), as GradWeaver's.
    "maxPool": (node, ctx) => {
        const x = node.inputs[0];
        const fill = castValues(Float64Array.of(lowestOf(x.dtype)), x.dtype)[0];
        ctx.helper("_pool_windows");
        return `${ctx.helper("_max_pool")}(${ctx.ref(x)}, ${poolArguments(node)}, ${literal(fill, getDType(x.dtype).kind)})`;
    },
    "avgPool": (node, ctx) => {
        const calculated = result(node) === "float64" ? "float64" : "float32";
        ctx.helper("_pool_windows");
        const mean = `${ctx.helper("_avg_pool")}(${ctx.tensor(node.inputs[0], calculated)}, ${poolArguments(node)})`;
        return calculated === result(node) ? mean : `${mean}.to(${torchDType(result(node))})`;
    }
};
