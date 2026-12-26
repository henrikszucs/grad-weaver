// The shaders of takeAlong (elements along an axis picked by indices of the value's own shape) and
// addAlong (values added up into place along it), each the gradient of the other
// (ops/definitions/along.js), on WebGL. A value is seen as [outer, along, inner] around the axis,
// as the reference kernels see it, with an index for every position. Indices are read as gather's
// are (gather.js): on "webgl", int32 indices as the whole floats the device holds them as
// (indices.js).

import { sizeOf } from "../../../core/graph/shape.js";
import { around } from "../../../ops/reference/util.js";
import { Glsl, round, widen, ZERO } from "../glsl/index.js";
import { movedLiteral, rowOf } from "./gather.js";

// Each result element copies x's element at its index, as stored. A bad index gives zeros: the
// value of the dtype nearest to 0, as on the host.
export function takeAlongShader(node, target) {
    const glsl = new Glsl(target);
    const [x, indices] = node.inputs;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const [, count] = around(indices.shape, node.attrs.axis);
    const index = rowOf(glsl, indices.dtype, length);
    const outer = glsl.div("i", count * inner);
    const body = [
        `${glsl.computeOf(indices.dtype)} index = input1_at(i);`,
        `${glsl.computeOf(glsl.moved)} result = ${movedLiteral(glsl, 0, node.output.dtype)};`,
        `if (${index.valid("index")}) {`,
        glsl.code`    result = input0_at((${outer} * ${length} + ${index.row("index")}) * ${inner} + ${glsl.mod("i", inner)});`,
        "}"
    ];
    return glsl.source({
        "inputs": [{ "count": sizeOf(x.shape), "dtype": glsl.moved }, { "count": sizeOf(indices.shape), "dtype": indices.dtype }],
        "count": sizeOf(node.output.shape),
        body,
        "results": [{ "value": "result", "dtype": glsl.moved }]
    });
}

// Each result element looks at the indices of its column (its position along the axis aside) in
// order and adds the values of those that name its position, as indexAdd's does (pick.js).
export function addAlongShader(node, target) {
    const glsl = new Glsl(target);
    const [values, indices] = node.inputs;
    const { dtype } = node.output;
    const [, count, inner] = around(values.shape, node.attrs.axis);
    const { size } = node.attrs;
    const type = glsl.computeOf(dtype);
    const index = rowOf(glsl, indices.dtype, size);
    const body = [
        `${glsl.index} position = ${glsl.mod(glsl.div("i", inner), size)};`,
        glsl.code`${glsl.index} first = ${glsl.div("i", size * inner)} * ${count * inner} + ${glsl.mod("i", inner)};`,
        `${type} sum = ${ZERO[type]};`,
        `${glsl.loop("p", count)} {`,
        glsl.code`    ${glsl.index} at = first + p * ${inner};`,
        `    ${glsl.computeOf(indices.dtype)} index = input1_at(at);`,
        `    if (${index.valid("index")} && ${index.row("index")} == position) {`,
        `        ${glsl.computeOf(values.dtype)} v = input0_at(at);`,
        `        sum += ${widen(glsl, "v", values.dtype, type)};`,
        "    }",
        "}"
    ];
    return glsl.source({
        "inputs": node.inputs.map((input) => ({ "count": sizeOf(input.shape), "dtype": input.dtype })),
        "count": sizeOf(node.output.shape),
        body,
        "results": [{ "value": round(glsl, "sum", dtype), dtype }]
    });
}
