// The shader of resample (ops/definitions/resample.js): one invocation per result element, which
// walks its slots of the table of taps (definitions/resample-taps.js, gpuTable()), a constant of
// the kernel that the plan puts on the GPU once, and sums weight times input in the type the result
// is calculated in, rounded once as it is stored. The table is made on the host, in doubles, so
// the GPU multiplies by the numbers the host does. Nearest copies its element as stored, and its
// transpose adds (integers wrap, as on the host). A value is seen as [outer, along, inner] around
// the axis, as the reference kernel sees it.

import { sizeOf } from "../../../core/graph/shape.js";
import { gpuTable, methodOf, tapsOfNode } from "../../../ops/definitions/resample-taps.js";
import { around } from "../../../ops/reference/util.js";
import { gridFor, Shader, WORKGROUP, ZERO } from "../wgsl/index.js";

export function resampleShader(node, target) {
    const shader = new Shader(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const table = tapsOfNode(x.shape, node.attrs, dtype);
    const { count, taps } = table;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const total = sizeOf(node.output.shape);
    const grid = gridFor(total, WORKGROUP, shader.maxWorkgroups);
    const type = shader.computeOf(dtype);
    const nearest = methodOf(node.attrs.method) === "nearest";
    const lines = [
        ...shader.buffers([x.dtype, "float32"], [dtype]),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${total}u) {`,
        "        return;",
        "    }",
        `    let slots = ((i / ${inner}u) % ${count}u) * ${2 * taps}u;`,
        `    let first = (i / ${count * inner}u) * ${length * inner}u + i % ${inner}u;`
    ];
    if (nearest && !node.attrs.transposed) {
        lines.push(`    output0[i] = input0[first + u32(input1[slots]) * ${inner}u];`);
    } else {
        const value = shader.widen(shader.load(`input0[first + u32(index) * ${inner}u]`, x.dtype), x.dtype, type);
        lines.push(
            `    var sum = ${ZERO[type]};`,
            `    for (var t = 0u; t < ${2 * taps}u; t += 2u) {`,
            "        let index = input1[slots + t];",
            "        if (index < 0.0) {",
            "            break;",
            "        }",
            nearest ? `        sum = sum + ${value};` : `        sum = sum + input1[slots + t + 1u] * ${value};`,
            "    }",
            `    output0[i] = ${shader.store(shader.round("sum", dtype), dtype)};`
        );
    }
    lines.push("}");
    return { "source": shader.source(lines), "workgroups": grid.workgroups, "count": total, "constants": [{ "values": gpuTable(table), "dtype": "float32" }] };
}
