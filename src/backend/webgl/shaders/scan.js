// The shaders of argMax (the index of the largest element along an axis) and cumulativeSum (running
// sums along an axis) on WebGL: see ops/definitions/reduce.js and scan.js. A value is seen as
// [outer, along, inner] around the axis, as the reference kernels see it. argMax's result is
// int32, which "webgl" holds as indices (indices.js): the index is of the dialect's index type, a
// whole float there, since GLSL ES 1.00 promises no int that holds it. Sums of int32 run on the
// host there.

import { sizeOf } from "../../../core/graph/shape.js";
import { around } from "../../../ops/reference/util.js";
import { Glsl, round, widen, ZERO } from "../glsl/index.js";

// Each result walks its row: a later element takes the place of the largest so far only if it is
// larger, or NaN (tested on the bits, in GLSL ES 3.00), and after a NaN nothing does, as on the host.
export function argMaxShader(node, target) {
    const glsl = new Glsl(target);
    const [x] = node.inputs;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const type = glsl.computeOf(x.dtype);
    const isNaN = (value) => (type === "float" && glsl.version === 2 ? `(floatBitsToUint(${value}) & 0x7fffffffu) > 0x7f800000u` : "false");
    const body = [`${glsl.index} index = ${glsl.literal(0)};`];
    if (length > 0) {
        body.push(
            glsl.code`${glsl.index} first = ${glsl.div("i", inner)} * ${length * inner} + ${glsl.mod("i", inner)};`,
            `${type} largest = input0_at(first);`,
            "bool found = false;",
            `${glsl.loop("j", length)} {`,
            "    if (!found) {",
            glsl.code`        ${type} value = input0_at(first + j * ${inner});`,
            `        if (${isNaN("value")}) {`,
            "            index = j;",
            "            found = true;",
            "        } else if (value > largest) {",
            "            largest = value;",
            "            index = j;",
            "        }",
            "    }",
            "}"
        );
    }
    return glsl.source({
        "inputs": [{ "count": sizeOf(x.shape), "dtype": x.dtype }],
        "count": sizeOf(node.output.shape),
        body,
        // An index is of the type int32 is calculated in: an int, or on "webgl" a float.
        "results": [{ "value": "index", "dtype": node.output.dtype }]
    });
}

// Each result element adds up its row up to itself, in the order the host does (from the end of
// the row if reversed), in the type it is calculated in: float32 for floats; integers wrap. A
// row's elements each walk it, so the work grows with the square of its length.
export function cumulativeSumShader(node, target) {
    const glsl = new Glsl(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const { exclusive, reverse } = node.attrs;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const type = glsl.computeOf(dtype);
    const taken = `p ${reverse ? ">" : "<"}${exclusive ? "" : "="} position`;
    const body = [
        `${glsl.index} position = ${glsl.mod(glsl.div("i", inner), length)};`,
        glsl.code`${glsl.index} first = ${glsl.div("i", length * inner)} * ${length * inner} + ${glsl.mod("i", inner)};`,
        `${type} sum = ${ZERO[type]};`,
        `${glsl.loop("q", length)} {`,
        glsl.code`    ${glsl.index} p = ${reverse ? glsl.code`${length - 1} - q` : "q"};`,
        `    if (${taken}) {`,
        glsl.code`        ${glsl.computeOf(x.dtype)} v = input0_at(first + p * ${inner});`,
        `        sum += ${widen(glsl, "v", x.dtype, type)};`,
        "    }",
        "}"
    ];
    return glsl.source({
        "inputs": [{ "count": sizeOf(x.shape), "dtype": x.dtype }],
        "count": sizeOf(node.output.shape),
        body,
        "results": [{ "value": round(glsl, "sum", dtype), dtype }]
    });
}
