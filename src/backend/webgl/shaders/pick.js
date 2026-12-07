// The shaders of indexSelect (slices along an axis picked by integer indices) and indexAdd (slices
// added up into place along it), each the gradient of the other (ops/definitions/pick.js), on
// WebGL. A value is seen as [outer, along, inner] around the axis, as the reference kernels see
// it. Indices are read as gather's are (gather.js): "webgl" holds no int32, so there int32
// indices leave the op to the host.

import { normalizeAxis, sizeOf } from "../../../core/graph/shape.js";
import { Glsl, round, widen, ZERO } from "../glsl/index.js";
import { movedLiteral, rowOf } from "./gather.js";

// The sizes of [along, inner] of a shape around an axis.
export function around(shape, axis) {
    const along = normalizeAxis(axis, shape.length);
    return [shape[along], sizeOf(shape.slice(along + 1))];
}

// Each result element copies its element of the slice its index names, as stored. A bad index
// gives zeros: the value of the dtype nearest to 0, as on the host.
export function indexSelectShader(node, target) {
    const glsl = new Glsl(target);
    const [x, indices] = node.inputs;
    const [length, inner] = around(x.shape, node.attrs.axis);
    const count = indices.shape[0];
    const index = rowOf(glsl, indices.dtype, length);
    const outer = glsl.div("i", count * inner);
    const body = [
        `${glsl.computeOf(indices.dtype)} index = input1_at(${glsl.mod(glsl.div("i", inner), count)});`,
        `${glsl.computeOf(glsl.moved)} result = ${movedLiteral(glsl, 0, node.output.dtype)};`,
        `if (${index.valid("index")}) {`,
        glsl.code`    result = input0_at((${outer} * ${length} + ${index.row("index")}) * ${inner} + ${glsl.mod("i", inner)});`,
        "}"
    ];
    return glsl.source({
        "inputs": [{ "count": sizeOf(x.shape), "dtype": glsl.moved }, { "count": count, "dtype": indices.dtype }],
        "count": sizeOf(node.output.shape),
        body,
        "results": [{ "value": "result", "dtype": glsl.moved }]
    });
}

// Each result element looks at every index in order and adds the values of those that name its
// slice, as scatterAdd's does (gather.js).
export function indexAddShader(node, target) {
    const glsl = new Glsl(target);
    const [values, indices] = node.inputs;
    const { dtype } = node.output;
    const [count, inner] = around(values.shape, node.attrs.axis);
    const { size } = node.attrs;
    const type = glsl.computeOf(dtype);
    const index = rowOf(glsl, indices.dtype, size);
    const body = [
        `${glsl.index} slice = ${glsl.mod(glsl.div("i", inner), size)};`,
        glsl.code`${glsl.index} first = ${glsl.div("i", size * inner)} * ${count * inner} + ${glsl.mod("i", inner)};`,
        `${type} sum = ${ZERO[type]};`,
        `${glsl.loop("p", count)} {`,
        `    ${glsl.computeOf(indices.dtype)} index = input1_at(p);`,
        `    if (${index.valid("index")} && ${index.row("index")} == slice) {`,
        glsl.code`        ${glsl.computeOf(values.dtype)} v = input0_at(first + p * ${inner});`,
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
