// The shaders of argMax (the index of the largest element along an axis) and cumulativeSum (running
// sums along an axis), each of which walks rows along one axis, many long rows of neighbours in bands: see ops/definitions/reduce.js and
// scan.js. A value is seen as [outer, along, inner] around the axis, as the reference kernels see it.

import { sizeOf } from "../../../core/graph/shape.js";
import { around } from "../../../ops/reference/util.js";
import { perElement, rowBands, shaderFor, ZERO } from "../wgsl/index.js";

// Whether a float of a compute type is NaN, from its bits: WGSL may assume that arithmetic sees no
// NaN. f64 is the "vulkan" backend's, which builds these shaders too.
const isNaN = (value, type) => (type === "f64"
    ? `((bitcast<u64>(${value}) & 0x7fffffffffffffff) > 0x7ff0000000000000)`
    : `((bitcast<u32>(${value}) & 0x7fffffffu) > 0x7f800000u)`);

// The head of a shader with one invocation for each of `count` rows or results from `first` on,
// numbered `o`.
function head(shader, inputs, outputs, count, first = 0) {
    const { lines, workgroups } = perElement(count, shader.maxWorkgroups, "o", [], first);
    return { workgroups, "lines": [...shader.buffers(inputs, outputs), "", ...lines] };
}

// A kernel's passes: `shader(node, target, first, count)` for each band of its rows (rowBands()),
// `rowsOf(node, length)` of them.
const inBands = (shader, rowsOf) => (node, target) => {
    const [, length, inner] = around(node.inputs[0].shape, node.attrs.axis);
    const rows = rowsOf(node, length);
    return { "passes": rowBands(rows, length, inner).map(([first, count]) => shader(node, target, first, count)), "scratch": 0 };
};

// One invocation per result, which walks its row: a later element takes the place of the largest
// so far only if it is larger, or NaN, and after a NaN nothing does, as on the host.
function argMaxShader(node, target, first, count) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const { workgroups, lines } = head(shader, [x.dtype], [node.output.dtype], count, first);
    const type = shader.computeOf(x.dtype);
    const float = type === "f32" || type === "f64";
    const read = (offset) => shader.load(`input0[first + ${offset}]`, x.dtype);
    if (length === 0) {
        lines.push("    output0[o] = 0i;");
    } else {
        lines.push(
            `    let first = (o / ${inner}u) * ${length * inner}u + o % ${inner}u;`,
            "    var index = 0i;",
            `    var largest = ${read("0u")};`,
            `    for (var j = 1u; j < ${length}u; j++) {`,
            ...(float ? [`        if (${isNaN("largest", type)}) {`, "            break;", "        }"] : []),
            `        let value = ${read(`j * ${inner}u`)};`,
            `        if (${float ? `${isNaN("value", type)} || ` : ""}value > largest) {`,
            "            largest = value;",
            "            index = i32(j);",
            "        }",
            "    }",
            "    output0[o] = index;"
        );
    }
    lines.push("}");
    return { "source": shader.source(lines), workgroups, count };
}

/** argMax: argMaxShader() over the results, in bands. Returns { passes, scratch }. */
export const argMaxPasses = inBands(argMaxShader, (node) => sizeOf(node.output.shape));

// One invocation per row, which keeps the running sum in the type the result is calculated in
// (float32 for floats; integers wrap, as on the host) and stores each element rounded.
function cumulativeSumShader(node, target, first, count) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const { exclusive, reverse } = node.attrs;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const type = shader.computeOf(dtype);
    const { workgroups, lines } = head(shader, [x.dtype], [dtype], count, first);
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
    return { "source": shader.source(lines), workgroups, count };
}

/** cumulativeSum: cumulativeSumShader() over the rows, in bands. Returns { passes, scratch }. */
export const cumulativeSumPasses = inBands(cumulativeSumShader, (node, length) => (length === 0 ? 0 : sizeOf(node.inputs[0].shape) / length));
