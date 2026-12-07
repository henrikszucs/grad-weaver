// The shaders of indexSelect (slices along an axis picked by integer indices) and indexAdd (slices
// added up into place along it), each the gradient of the other. See ops/definitions/pick.js. A
// value is seen as [outer, along, inner] around the axis, as the reference kernels see it.

import { normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import { gridFor, Shader, WORKGROUP, ZERO } from "../wgsl/index.js";
import { rowOf } from "./gather.js";

// The sizes of [along, inner] of a shape around an axis.
export function around(shape, axis) {
    const along = normalizeAxis(axis, shape.length);
    return [shape[along], sizeOf(shape.slice(along + 1))];
}

// One invocation per result element, which copies its element of the slice its index names, as
// stored. A bad index gives zeros: the value of the dtype nearest to 0, as on the host.
export function indexSelectShader(node, target) {
    const shader = new Shader(target);
    const [x, indices] = node.inputs;
    const { dtype } = node.output;
    const [length, inner] = around(x.shape, node.attrs.axis);
    const count = indices.shape[0];
    const total = sizeOf(node.output.shape);
    const grid = gridFor(total, WORKGROUP, shader.maxWorkgroups);
    const index = rowOf(shader, indices.dtype, length);
    const zero = shader.store(shader.round(ZERO[shader.computeOf(dtype)], dtype), dtype);
    const lines = [
        ...shader.buffers([x.dtype, indices.dtype], [dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${total}u) {`,
        "        return;",
        "    }",
        `    let index = input1[(i / ${inner}u) % ${count}u];`,
        `    if (${index.valid("index")}) {`,
        `        output0[i] = input0[((i / ${count * inner}u) * ${length}u + ${index.row("index")}) * ${inner}u + i % ${inner}u];`,
        "    } else {",
        `        output0[i] = ${zero};`,
        "    }",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, "count": total };
}

// One invocation per result element, which looks at every index in order and adds the values of
// those that name its slice. Exact for integers; its work grows with the indices times the result,
// as scatterAdd's does (gather.js).
export function indexAddShader(node, target) {
    const shader = new Shader(target);
    const [values, indices] = node.inputs;
    const { dtype } = node.output;
    const [count, inner] = around(values.shape, node.attrs.axis);
    const { size } = node.attrs;
    const total = sizeOf(node.output.shape);
    const grid = gridFor(total, WORKGROUP, shader.maxWorkgroups);
    const type = shader.computeOf(dtype);
    const index = rowOf(shader, indices.dtype, size);
    const lines = [
        ...shader.buffers([values.dtype, indices.dtype], [dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${total}u) {`,
        "        return;",
        "    }",
        `    let slice = (i / ${inner}u) % ${size}u;`,
        `    let first = (i / ${size * inner}u) * ${count * inner}u + i % ${inner}u;`,
        `    var sum = ${ZERO[type]};`,
        `    for (var p = 0u; p < ${count}u; p++) {`,
        `        if (${index.named("input1[p]", "slice")}) {`,
        `            let v = ${shader.load(`input0[first + p * ${inner}u]`, values.dtype)};`,
        `            sum += ${shader.widen("v", values.dtype, type)};`,
        "        }",
        "    }",
        `    output0[i] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, "count": total };
}
