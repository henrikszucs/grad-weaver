// The element-wise work that finishes a kernel's results (core/compiler/epilogues.js), in the
// kernels of the backends that write WGSL: of a unit { product, members, inputs, outputs } whose
// product's result only its group of members reads, the function `finish(at, c, p)` that the
// product's kernel calls for each value it would have stored (stored.js's storeLine()), `p` that
// value in the type the result is calculated in, `at` its place, `c` its channel (the index along
// the last axis, which the kernels have at hand). It loads the group's other inputs at that place,
// or where a broadcast reads them: a channel's value at `c`, which the kernels' neighbouring
// values share (a block of the tiled kernel's 64 values has 8 channels), where `at % channels`
// gave a remainder and an address a value, which ptxas held across the tiled kernel's sums and
// spilled on "cuda"; others through their steps. It works the members out with the backend's
// emitter (memberLines(): "webgpu"'s ../wgsl/elementwise.js, "vulkan"'s
// ../../vulkan/kernels/elementwise.js, as its own kernels of the group would), and writes the
// group's outputs at the value's place, a value at a time. The kernels that take a finish: the
// convolutions' tiled (conv-tiled.js), depthwise (depthwise-conv.js) and direct (conv.js) ones.

import { sameShape, sizeOf } from "../../../core/graph/shape.js";
import { broadcastSteps, offsetExpression } from "../wgsl/indexing.js";

/**
 * The finish of a unit at concrete `shapes`, for a kernel's `finish` argument: (shader) =>
 * { inputs, outputs, helpers }, the dtypes of the group's other inputs (bound after the product's
 * inputs, in the unit's order), of its outputs (bound in place of the product's result), and the
 * lines of `fn finish(at: u32, c: u32, p: <compute type>)` in `shader`, the kernel's, whose
 * helpers the members then use. `memberLines(shader, members, values, operands)` is the backend's
 * emitter.
 */
export function finishOf(unit, values, shapes, memberLines) {
    const { product } = unit;
    const shape = shapes[product.output];
    const dtype = values[product.output].dtype;
    const extras = unit.inputs.slice(product.inputs.length);
    // Where an input of `own` shape is read: at the value's place, at 0, at its channel (a value
    // a channel: its size the last axis's, which it has), or through its broadcast's steps.
    const placeOf = (own) => {
        if (sameShape(own, shape)) {
            return "at";
        }
        if (sizeOf(own) === 1) {
            return "0u";
        }
        return sizeOf(own) === shape.at(-1) && own.at(-1) === shape.at(-1) ? "c" : offsetExpression("at", shape, broadcastSteps(own, shape));
    };
    return (shader) => {
        const operands = new Map([[product.output, { "name": "p", dtype }]]);
        const loads = extras.map((input, k) => {
            const at = placeOf(shapes[input]);
            operands.set(input, { "name": `x${k}`, "dtype": values[input].dtype });
            return `    let x${k} = ${shader.load(`input${product.inputs.length + k}[${at}]`, values[input].dtype)};`;
        });
        const members = memberLines(shader, unit.members, values, operands);
        const stores = unit.outputs.map((output, k) => `    output${k}[at] = ${shader.store(operands.get(output).name, values[output].dtype)};`);
        return {
            "inputs": extras.map((input) => values[input].dtype),
            "outputs": unit.outputs.map((output) => values[output].dtype),
            "helpers": [`fn finish(at: u32, c: u32, p: ${shader.computeOf(dtype)}) {`, ...loads, ...members, ...stores, "}"]
        };
    };
}
