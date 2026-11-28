// Shaders of the ops that move elements without calculating (ops/definitions/shape.js):
// transpose and broadcastTo, which read each result element from an offset in the input, slice,
// and the parts of a concat. Elements are copied as they are stored.

import { normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { broadcastSteps, gridFor, offsetExpression, Shader, WORKGROUP } from "../wgsl/index.js";

// out[i] = in[offset(i)]: one invocation per result element. Input and result have the same
// dtype, so elements are copied as they are stored.
function gatherShader(input, output, steps, target) {
    const shader = new Shader(target);
    const count = sizeOf(output.shape);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const lines = [
        ...shader.buffers([input.dtype], [output.dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${count}u) {`,
        "        return;",
        "    }",
        `    output0[i] = input0[${offsetExpression("i", output.shape, steps)}];`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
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
    const shader = new Shader(target);
    const [x] = node.inputs;
    const { axis, start, size } = node.attrs;
    const along = normalizeAxis(axis, x.shape.length);
    const inner = sizeOf(x.shape.slice(along + 1));
    const whole = x.shape[along] * inner;
    const part = size * inner;
    const count = sizeOf(node.output.shape);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const lines = [
        ...shader.buffers([x.dtype], [node.output.dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${count}u) {`,
        "        return;",
        "    }",
        `    output0[i] = input0[(i / ${part}u) * ${whole}u + ${start * inner}u + i % ${part}u];`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}

// Copies one input of a concat into its place in the result. A concat runs one of these per
// input, so that it binds two buffers at a time however many inputs it has. `offset` is where
// the input starts along the axis.
export function concatPartShader(input, output, along, offset, target) {
    const shader = new Shader(target);
    const inner = sizeOf(output.shape.slice(along + 1));
    const part = input.shape[along] * inner;
    const total = output.shape[along] * inner;
    const count = sizeOf(input.shape);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const lines = [
        ...shader.buffers([input.dtype], [output.dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${count}u) {`,
        "        return;",
        "    }",
        `    output0[(i / ${part}u) * ${total}u + ${offset * inner}u + i % ${part}u] = input0[i];`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}
