// The convolutions of volumes, composite (see index.js): conv3d, its transpose and its kernel
// gradient. Volumes are [batch, depth, height, width, channels] (channels last), kernels
// [depth, height, width, input channels / groups, output channels], with conv2d's settings along
// three axes: strides and dilations [depth, down, across], pads [front, back, top, bottom, left,
// right]. Tap (d, i, j) reads the volume at (od * depth + d * dilationDepth - front, ...).
//
// Each is made of the 2-D op of the same kind (decision 3 of
// docs/plans/done/2026-12-07-ops-and-layers.md): for each depth tap of the kernel, in order, the
// depths it reads become images in the batch (a reshape), the 2-D op computes them with the
// tap's slice of the kernel, and its results go back to their depths (conv3d-taps.js). The taps'
// results are added in order, each rounded to the dtype before the next is added: that is what
// these ops compute. A tap skips the depths outside the volume, as conv2d skips the rows outside
// an image. As with conv2d, the gradients of each are the other two, so the backward pass keeps
// no copies of the depths.

import { formatShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { checkGroups, checkInput, checkKernel, checkSettings, checkSize, resultOf } from "../conv-shapes.js";
import { arithmetic } from "../rules.js";
import { depthAxis, depthTaps, imagesOf, placed, planar, summed, tapOf, zerosOf } from "./conv3d-taps.js";

const ATTRS = {
    "strides": { "type": "ints", "default": [1, 1, 1] },
    "padding": { "type": "string", "default": "valid" },
    "pads": { "type": "ints", "default": null },
    "dilations": { "type": "ints", "default": [1, 1, 1] },
    "groups": { "type": "int", "default": 1 }
};
const SETTINGS = ["strides", "padding", "dilations", "groups", "pads"];

// The attributes of a node, as the arguments its gradients take after their inputs.
const settingsOf = (attrs) => SETTINGS.map((name) => attrs[name]);

// The [depth, height, width] of a volume, a kernel or a size.
const sizesOf = (shape) => shape.slice(0, 3);

// The result of convolving [batch, depth, height, width] with this kernel.
defineOp({
    "name": "conv3d",
    "inputs": ["x", "kernel"],
    "attrs": ATTRS,
    "args": SETTINGS,
    "shape": ([x, kernel], attrs) => {
        checkSettings("conv3d", attrs, 3);
        checkInput("conv3d", x, "a volume", 3);
        checkKernel("conv3d", kernel, 3);
        if (kernel[3] * attrs.groups !== x[4]) {
            throw new RangeError(`"conv3d": the kernel ${formatShape(kernel)} in ${attrs.groups} group(s) takes ${kernel[3] * attrs.groups} channels, but the volume ${formatShape(x)} has ${x[4]}.`);
        }
        checkGroups("conv3d", kernel[4], attrs.groups, "the kernel's");
        return [x[0], ...resultOf("conv3d", x, kernel, attrs, 3), kernel[4]];
    },
    "dtype": ([x, kernel]) => arithmetic(x, kernel),
    "grad": (ops, [x, kernel], outputs, [g], attrs) => [
        ops.conv3dTranspose(g, kernel, sizesOf(x.shape.slice(1)), ...settingsOf(attrs)),
        ops.conv3dKernelGradient(x, g, sizesOf(kernel.shape), ...settingsOf(attrs))
    ],
    "decompose": (ops, [x, kernel], attrs) => {
        const sizes = sizesOf(x.shape.slice(1));
        const along = depthAxis(sizes, kernel.shape, attrs);
        const parts = depthTaps(sizes[0], kernel.shape[0], along, attrs.strides[0], attrs.dilations[0]).map(({ t, first, count, input }) => {
            const images = ops.conv2d(imagesOf(ops, x, input, count, attrs.strides[0]), tapOf(ops, kernel, t), ...planar(attrs));
            return placed(ops, images, count, first, 1, along.out);
        });
        const shape = [x.shape[0], ...resultOf("conv3d", x.shape, kernel.shape, attrs, 3), kernel.shape[4]];
        return summed(ops, parts, shape, arithmetic(x.dtype, kernel.dtype));
    }
});

/**
 * The transpose of conv3d: conv3d's gradient with respect to its input, and the op that makes
 * volumes larger. `size` is the [depth, height, width] of the result, which has
 * kernel[3] * groups channels; convolving the result gives the shape of `x`.
 */
defineOp({
    "name": "conv3dTranspose",
    "inputs": ["x", "kernel"],
    "attrs": { "size": { "type": "ints" }, ...ATTRS },
    "args": ["size", ...SETTINGS],
    "shape": ([x, kernel], attrs) => {
        checkSettings("conv3dTranspose", attrs, 3);
        checkInput("conv3dTranspose", x, "an input", 3);
        checkKernel("conv3dTranspose", kernel, 3);
        checkSize("conv3dTranspose", attrs.size, "the size of its result", 3);
        checkGroups("conv3dTranspose", kernel[4], attrs.groups, "the kernel's");
        const result = [x[0], ...attrs.size, kernel[3] * attrs.groups];
        const convolvedBack = resultOf("conv3dTranspose", result, kernel, attrs, 3);
        if (kernel[4] !== x[4] || convolvedBack.some((size, axis) => size !== x[axis + 1])) {
            throw new RangeError(`"conv3dTranspose": convolving ${formatShape(result)} with the kernel ${formatShape(kernel)} gives [batch, ${convolvedBack.join(", ")}, ${kernel[4]}], not the input's ${formatShape(x)}.`);
        }
        return result;
    },
    "dtype": ([x, kernel]) => arithmetic(x, kernel),
    "grad": (ops, [x, kernel], outputs, [g], attrs) => [
        ops.conv3d(g, kernel, ...settingsOf(attrs)),
        ops.conv3dKernelGradient(g, x, sizesOf(kernel.shape), ...settingsOf(attrs))
    ],
    "decompose": (ops, [x, kernel], attrs) => {
        const { size } = attrs;
        const along = depthAxis(size, kernel.shape, attrs);
        const parts = depthTaps(size[0], kernel.shape[0], along, attrs.strides[0], attrs.dilations[0]).map(({ t, first, count, input }) => {
            const images = ops.conv2dTranspose(imagesOf(ops, x, first, count, 1), tapOf(ops, kernel, t), size.slice(1), ...planar(attrs));
            return placed(ops, images, count, input, attrs.strides[0], size[0]);
        });
        return summed(ops, parts, [x.shape[0], ...size, kernel.shape[3] * attrs.groups], arithmetic(x.dtype, kernel.dtype));
    }
});

/**
 * conv3d's gradient with respect to a kernel of `size` [depth, height, width]: each kernel
 * element is the sum of the image element it multiplied times `gradient` there; each depth tap's
 * is conv2dKernelGradient's of the depths it read, in the batch. The result is
 * [depth, height, width, x's channels / groups, gradient's channels].
 */
defineOp({
    "name": "conv3dKernelGradient",
    "inputs": ["x", "gradient"],
    "attrs": { "size": { "type": "ints" }, ...ATTRS },
    "args": ["size", ...SETTINGS],
    "shape": ([x, gradient], attrs) => {
        checkSettings("conv3dKernelGradient", attrs, 3);
        checkInput("conv3dKernelGradient", x, "a volume", 3);
        checkInput("conv3dKernelGradient", gradient, "a gradient", 3);
        checkSize("conv3dKernelGradient", attrs.size, "the kernel's size", 3);
        checkGroups("conv3dKernelGradient", x[4], attrs.groups, "the volume's");
        checkGroups("conv3dKernelGradient", gradient[4], attrs.groups, "the gradient's");
        const kernel = [...attrs.size, x[4] / attrs.groups, gradient[4]];
        const convolvedShape = [x[0], ...resultOf("conv3dKernelGradient", x, kernel, attrs, 3), gradient[4]];
        if (gradient[0] !== x[0] || convolvedShape.some((size, axis) => axis > 0 && axis < 4 && size !== gradient[axis])) {
            throw new RangeError(`"conv3dKernelGradient": convolving ${formatShape(x)} with a ${attrs.size.join(" x ")} kernel gives ${formatShape(convolvedShape)}, not the gradient's ${formatShape(gradient)}.`);
        }
        return kernel;
    },
    "dtype": ([x, gradient]) => arithmetic(x, gradient),
    "grad": (ops, [x, gradient], outputs, [g], attrs) => [
        ops.conv3dTranspose(gradient, g, sizesOf(x.shape.slice(1)), ...settingsOf(attrs)),
        ops.conv3d(x, g, ...settingsOf(attrs))
    ],
    "decompose": (ops, [x, gradient], attrs) => {
        const { size } = attrs;
        const sizes = sizesOf(x.shape.slice(1));
        const along = depthAxis(sizes, size, attrs);
        const taps = new Map(depthTaps(sizes[0], size[0], along, attrs.strides[0], attrs.dilations[0]).map((tap) => [tap.t, tap]));
        const tapShape = [...size.slice(1), x.shape[4] / attrs.groups, gradient.shape[4]];
        const dtype = arithmetic(x.dtype, gradient.dtype);
        const parts = Array.from({ "length": size[0] }, (_, t) => {
            const tap = taps.get(t);
            if (tap === undefined) {
                return zerosOf(ops, tapShape, dtype);
            }
            return ops.conv2dKernelGradient(imagesOf(ops, x, tap.input, tap.count, attrs.strides[0]), imagesOf(ops, gradient, tap.first, tap.count, 1), size.slice(1), ...planar(attrs));
        });
        return ops.stack(parts, 0);
    }
});
