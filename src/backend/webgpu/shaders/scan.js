// The shaders of argMax (the index of the largest element along an axis) and cumulativeSum (running
// sums along an axis), each of which walks rows along one axis: see ops/definitions/reduce.js and
// scan.js. A value is seen as [outer, along, inner] around the axis, as the reference kernels see it.

import { sizeOf } from "../../../core/graph/shape.js";
import { around } from "../../../ops/reference/util.js";
import { gridFor, Shader, WORKGROUP, ZERO } from "../wgsl/index.js";

// Whether an f32 is NaN, from its bits: WGSL may assume that arithmetic sees no NaN.
const isNaN = (value) => `((bitcast<u32>(${value}) & 0x7fffffffu) > 0x7f800000u)`;

// The head of a shader with one invocation for each of `count` rows or results, numbered `o`.
function head(shader, inputs, outputs, count) {
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const lines = [
        ...shader.buffers(inputs, outputs),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let o = id.x + id.y * ${grid.stride}u;`,
        `    if (o >= ${count}u) {`,
        "        return;",
        "    }"
    ];
    return { grid, lines };
}

// One invocation per result, which walks its row: a later element takes the place of the largest
// so far only if it is larger, or NaN, and after a NaN nothing does, as on the host.
export function argMaxShader(node, target) {
    const shader = new Shader(target);
    const [x] = node.inputs;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const results = sizeOf(node.output.shape);
    const { grid, lines } = head(shader, [x.dtype], [node.output.dtype], results);
    const float = shader.computeOf(x.dtype) === "f32";
    const read = (offset) => shader.load(`input0[first + ${offset}]`, x.dtype);
    if (length === 0) {
        lines.push("    output0[o] = 0i;");
    } else {
        lines.push(
            `    let first = (o / ${inner}u) * ${length * inner}u + o % ${inner}u;`,
            "    var index = 0i;",
            `    var largest = ${read("0u")};`,
            `    for (var j = 1u; j < ${length}u; j++) {`,
            ...(float ? [`        if (${isNaN("largest")}) {`, "            break;", "        }"] : []),
            `        let value = ${read(`j * ${inner}u`)};`,
            `        if (${float ? `${isNaN("value")} || ` : ""}value > largest) {`,
            "            largest = value;",
            "            index = i32(j);",
            "        }",
            "    }",
            "    output0[o] = index;"
        );
    }
    lines.push("}");
    return { "source": shader.source(lines), "workgroups": grid.workgroups, "count": results };
}

// One invocation per row, which keeps the running sum in the type the result is calculated in
// (float32 for floats; integers wrap, as on the host) and stores each element rounded.
export function cumulativeSumShader(node, target) {
    const shader = new Shader(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const { exclusive, reverse } = node.attrs;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const rows = length === 0 ? 0 : sizeOf(x.shape) / length;
    const type = shader.computeOf(dtype);
    const { grid, lines } = head(shader, [x.dtype], [dtype], rows);
    const store = `output0[at] = ${shader.store(shader.round("sum", dtype), dtype)};`;
    lines.push(
        `    let first = (o / ${inner}u) * ${length * inner}u + o % ${inner}u;`,
        `    var sum = ${ZERO[type]};`,
        `    for (var j = 0u; j < ${length}u; j++) {`,
        `        let at = first + ${reverse ? `(${length - 1}u - j)` : "j"} * ${inner}u;`,
        `        let x = ${shader.load("input0[at]", x.dtype)};`,
        ...(exclusive ? [`        ${store}`] : []),
        `        sum = sum + ${shader.widen("x", x.dtype, type)};`,
        ...(exclusive ? [] : [`        ${store}`]),
        "    }",
        "}"
    );
    return { "source": shader.source(lines), "workgroups": grid.workgroups, "count": rows };
}
