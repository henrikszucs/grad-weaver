// Shaders of the ops that move elements without calculating (ops/definitions/shape.js):
// transpose and broadcastTo, which read each result element from an offset in the input, slice,
// and the parts of a concat. Elements are copied as they are stored.

import { normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { broadcastSteps, offsetExpression, perElement, shaderFor } from "../wgsl/index.js";

// out[i] = in[offset(i)]: one invocation per result element. Input and result have the same
// dtype, so elements are copied as they are stored.
function gatherShader(input, output, steps, target) {
    const shader = shaderFor(target);
    const count = sizeOf(output.shape);
    const main = perElement(count, shader.maxWorkgroups);
    const lines = [
        ...shader.buffers([input.dtype], [output.dtype]),
        "",
        ...main.lines,
        `    output0[i] = input0[${offsetExpression("i", output.shape, steps)}];`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}

export function transposeShader(node, target) {
    const [x] = node.inputs;
    const strides = stridesOf(x.shape);
    // Moving along result dimension d moves along input dimension axes[d].
    const axes = transposeAxes(node.attrs.axes, x.shape.length);
    return gatherShader(x, node.output, axes.map((axis) => strides[axis]), target);
}

export function broadcastShader(node, target) {
    const [x] = node.inputs;
    return gatherShader(x, node.output, broadcastSteps(x.shape, node.output.shape), target);
}

// One invocation per result element; elements are copied as they are stored.
export function sliceShader(node, target) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const { axis, start, size } = node.attrs;
    const along = normalizeAxis(axis, x.shape.length);
    const inner = sizeOf(x.shape.slice(along + 1));
    const whole = x.shape[along] * inner;
    const part = size * inner;
    const count = sizeOf(node.output.shape);
    const main = perElement(count, shader.maxWorkgroups);
    const lines = [
        ...shader.buffers([x.dtype], [node.output.dtype]),
        "",
        ...main.lines,
        `    output0[i] = input0[(i / ${part}u) * ${whole}u + ${start * inner}u + i % ${part}u];`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}

// The inputs of a concat one dispatch copies, at most: with the result, the 8 storage buffers a
// shader stage has on any WebGPU device. A recurrent layer's 200 steps joined took 200 dispatches,
// a fifth of the 1,000 that a training step of 3,424 spent joining (docs/plans/done/2026-12-21-zoo-gaps-and-float32.md).
const JOINED = 7;

// Copies some inputs of a concat (`parts`: { input, offset }, where each starts along the axis)
// into their places in the result: an invocation per element of them, which finds its input by
// the elements before it.
function concatPartShader(parts, output, along, target) {
    const shader = shaderFor(target);
    const inner = sizeOf(output.shape.slice(along + 1));
    const total = output.shape[along] * inner;
    const count = parts.reduce((sum, { input }) => sum + sizeOf(input.shape), 0);
    const main = perElement(count, shader.maxWorkgroups);
    let before = 0;
    const copies = parts.flatMap(({ input, offset }, k) => {
        const part = input.shape[along] * inner;
        const size = sizeOf(input.shape);
        const lines = [
            `${k === 0 ? "" : "} else "}if (i < ${before + size}u) {`,
            `        let j = i - ${before}u;`,
            `        output0[(j / ${part}u) * ${total}u + ${offset * inner}u + j % ${part}u] = input${k}[j];`
        ];
        before += size;
        return lines.map((line, n) => (n === 0 ? `    ${line}` : line));
    });
    const lines = [...shader.buffers(parts.map(({ input }) => input.dtype), [output.dtype]), "", ...main.lines, ...copies, "    }", "}"];
    return { "source": shader.source(lines), "workgroups": main.workgroups, count };
}

// concat: a dispatch per JOINED inputs (concatPartShader()), each binding them and the result.
// An empty input copies nothing, and is left out (its sizes would divide by 0).
export function concatPasses(node, target) {
    const along = normalizeAxis(node.attrs.axis, node.output.shape.length);
    let offset = 0;
    const parts = node.inputs.map((input, index) => {
        offset += input.shape[along];
        return { input, index, "offset": offset - input.shape[along] };
    }).filter(({ input }) => sizeOf(input.shape) > 0);
    const passes = [];
    for (let first = 0; first < parts.length; first += JOINED) {
        const group = parts.slice(first, first + JOINED);
        passes.push({ ...concatPartShader(group, node.output, along, target), "inputs": group.map(({ index }) => index) });
    }
    return { passes, "scratch": 0 };
}
