// Reference kernels of the element-wise ops (ops/definitions/elementwise.js). An operand of
// another shape is broadcast to the result's through an index map (util.js).

import { castValues } from "../../core/dtype/index.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { broadcastMap, wrapsAt32Bits } from "./util.js";

function unary(compute) {
    return ([x], attrs, output) => {
        const result = allocate(output);
        for (let i = 0; i < result.length; i++) {
            result[i] = compute(x.data[i]);
        }
        return result;
    };
}

function binary(compute) {
    return ([a, b], attrs, output) => {
        const result = allocate(output);
        const mapA = broadcastMap(a.shape, output.shape);
        const mapB = broadcastMap(b.shape, output.shape);
        for (let i = 0; i < result.length; i++) {
            result[i] = compute(a.data[mapA ? mapA[i] : i], b.data[mapB ? mapB[i] : i]);
        }
        return result;
    };
}

defineReferenceKernel("add", binary((a, b) => a + b));
defineReferenceKernel("sub", binary((a, b) => a - b));

// A product of two 32-bit integers can pass 2^53, where a double drops its low bits.
const multiply = binary((a, b) => a * b);
const multiplyWrapped = binary((a, b) => Math.imul(a, b));
defineReferenceKernel("mul", (inputs, attrs, output) => (wrapsAt32Bits(output.dtype) ? multiplyWrapped : multiply)(inputs, attrs, output));
defineReferenceKernel("div", binary((a, b) => a / b));
defineReferenceKernel("greater", binary((a, b) => (a > b ? 1 : 0)));
// NaN wins, and of two zeros +0 is the larger: what Math.max and Math.min do.
defineReferenceKernel("maximum", binary(Math.max));
defineReferenceKernel("minimum", binary(Math.min));

defineReferenceKernel("neg", unary((x) => -x));
defineReferenceKernel("abs", unary(Math.abs));
defineReferenceKernel("sqrt", unary(Math.sqrt));
defineReferenceKernel("exp", unary(Math.exp));
defineReferenceKernel("log", unary(Math.log));
defineReferenceKernel("tanh", unary(Math.tanh));

// Written so that NaN stays NaN.
defineReferenceKernel("relu", unary((x) => (x < 0 ? 0 : x)));

defineReferenceKernel("cast", ([x], attrs, output) => castValues(x.data, output.dtype));

defineReferenceKernel("select", ([condition, a, b], attrs, output) => {
    const result = allocate(output);
    const mapC = broadcastMap(condition.shape, output.shape);
    const mapA = broadcastMap(a.shape, output.shape);
    const mapB = broadcastMap(b.shape, output.shape);
    for (let i = 0; i < result.length; i++) {
        result[i] = condition.data[mapC ? mapC[i] : i] ? a.data[mapA ? mapA[i] : i] : b.data[mapB ? mapB[i] : i];
    }
    return result;
});

// The value passes through: its data is shared, not copied.
defineReferenceKernel("stopGradient", ([x]) => x.data);
