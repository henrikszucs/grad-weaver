// Reference kernels of the ops that rearrange or measure a tensor without calculating on its
// values (ops/definitions/shape.js).

import { normalizeAxis, sizeOf } from "../../core/graph/shape.js";
import { transposeAxes } from "../definitions/shape.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { broadcastMap, offsetMap, stridesOf } from "./util.js";

// The elements and their order stay the same, so the data is shared, not copied.
defineReferenceKernel("reshape", ([x]) => x.data);

defineReferenceKernel("transpose", ([x], attrs, output) => {
    const strides = stridesOf(x.shape);
    const axes = transposeAxes(attrs.axes, x.shape.length);
    // Moving along result dimension d moves along input dimension axes[d].
    const map = offsetMap(output.shape, axes.map((axis) => strides[axis]));
    const result = allocate(output);
    for (let i = 0; i < result.length; i++) {
        result[i] = x.data[map[i]];
    }
    return result;
});

defineReferenceKernel("broadcastTo", ([x], attrs, output) => {
    const map = broadcastMap(x.shape, output.shape);
    if (!map) {
        return x.data;
    }
    const result = allocate(output);
    for (let i = 0; i < result.length; i++) {
        result[i] = x.data[map[i]];
    }
    return result;
});

defineReferenceKernel("dim", ([x], attrs) => Int32Array.of(x.shape[normalizeAxis(attrs.axis, x.shape.length)]));

defineReferenceKernel("concat", (inputs, { axis }, output) => {
    const along = normalizeAxis(axis, output.shape.length);
    const outer = sizeOf(output.shape.slice(0, along));
    const inner = sizeOf(output.shape.slice(along + 1));
    const total = output.shape[along] * inner;
    const result = allocate(output);
    let offset = 0;
    for (const input of inputs) {
        const part = input.shape[along] * inner;
        for (let o = 0; o < outer; o++) {
            for (let k = 0; k < part; k++) {
                result[o * total + offset + k] = input.data[o * part + k];
            }
        }
        offset += part;
    }
    return result;
});

defineReferenceKernel("slice", ([x], { axis, start, size }, output) => {
    const along = normalizeAxis(axis, x.shape.length);
    const outer = sizeOf(x.shape.slice(0, along));
    const inner = sizeOf(x.shape.slice(along + 1));
    const whole = x.shape[along] * inner;
    const part = size * inner;
    const result = allocate(output);
    for (let o = 0; o < outer; o++) {
        for (let k = 0; k < part; k++) {
            result[o * part + k] = x.data[o * whole + start * inner + k];
        }
    }
    return result;
});
