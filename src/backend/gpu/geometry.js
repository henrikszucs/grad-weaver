// The sizes and steps that the shaders of both GPU backends work out of a node before they write
// its shader, each in its own language (webgpu/shaders/, webgl/shaders/): a convolution's strides,
// padding and dilations, the sequences of attention, and the axes a reduction keeps and reduces.

import { normalizeAxes } from "../../core/graph/shape.js";
import { MASKED } from "../../ops/definitions/composite/attention.js";
import { convolutionPadding } from "../../ops/definitions/conv.js";
import { transposeAxes } from "../../ops/definitions/shape.js";
import { stridesOf } from "../../ops/reference/util.js";

// The strides of a convolution, the padding before the first row and column of its image
// [height, width], and the dilations: the rows and columns from one tap to the next.
export function convolutionGeometry(node, height, width, kernelSize) {
    const [down, across] = node.attrs.strides;
    const [top, left] = convolutionPadding(height, width, kernelSize, node.attrs);
    const [tapDown, tapAcross] = node.attrs.dilations;
    return { down, across, top, left, tapDown, tapAcross };
}

// The sizes of an attention or attentionGrad node (and of those with dropout): query [batch,
// steps, heads, keyDim], key [batch, positions, heads, keyDim], value [batch, positions, heads,
// valueDim]; the mask's shape, and the causal mask.
export function attentionGeometry(node) {
    const [query, key, value, mask] = node.inputs;
    const [batch, steps, heads, keyDim] = query.shape;
    return { batch, steps, heads, keyDim, "positions": key.shape[1], "valueDim": value.shape[3], "maskShape": mask.shape, "causal": node.attrs.causal };
}

// MASKED, the score of a hidden position, as a literal of WGSL and GLSL (exact in float32).
export const HIDDEN = `${MASKED}.0`;

/**
 * The axes of a reduction of `shape` over `axes`: `reduced`, the set of them; the shape of the
 * axes kept and of those reduced, and for each of their dimensions the elements of the data that
 * a step along it moves (`keptStrides`, `reducedStrides`). The kept axes number the results (the
 * groups), the reduced axes the elements of each.
 */
export function reductionAxes(shape, axes) {
    const reduced = new Set(normalizeAxes(axes, shape.length));
    const strides = stridesOf(shape);
    const keptAxes = shape.map((_, axis) => axis).filter((axis) => !reduced.has(axis));
    const reducedAxes = [...reduced];
    return {
        reduced,
        "keptShape": keptAxes.map((axis) => shape[axis]),
        "keptStrides": keptAxes.map((axis) => strides[axis]),
        "reducedShape": reducedAxes.map((axis) => shape[axis]),
        "reducedStrides": reducedAxes.map((axis) => strides[axis])
    };
}

// An operand as a product reads it: its shape, and for a transpose of an input (matmulTransposed's
// axesA and axesB) the steps in the input that each of its dimensions moves; `steps` null where it
// is read as it is.
export function operandOf(input, axes) {
    if (axes === undefined || axes === null) {
        return { "shape": input.shape, "steps": null };
    }
    const order = transposeAxes(axes, input.shape.length);
    const strides = stridesOf(input.shape);
    return { "shape": order.map((axis) => input.shape[axis]), "steps": order.map((axis) => strides[axis]) };
}
