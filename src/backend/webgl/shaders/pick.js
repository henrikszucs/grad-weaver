// The shaders of indexSelect (slices along an axis picked by integer indices) and indexAdd (slices
// added up into place along it), each the gradient of the other, and indexMax (their largest kept
// in place of the sum), on WebGL (ops/definitions/pick.js). A value is seen as [outer, along,
// inner] around the axis, as the reference kernels see it. Indices are read as gather's are
// (gather.js): on "webgl", int32 indices as the whole floats the device holds them as (indices.js).

import { sizeOf } from "../../../core/graph/shape.js";
import { around } from "../../../ops/reference/util.js";
import { Glsl, maxOf, round, smallestOf, widen, ZERO } from "../glsl/index.js";
import { movedLiteral, rowOf } from "./gather.js";

// Each result element copies its element of the slice its index names, as stored. A bad index
// gives zeros: the value of the dtype nearest to 0, as on the host.
export function indexSelectShader(node, target) {
    const glsl = new Glsl(target);
    const [x, indices] = node.inputs;
    const [, length, inner] = around(x.shape, node.attrs.axis);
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

// What a result element keeps of the values whose index names its slice: their sum (indexAdd), or
// their largest from the dtype's smallest (indexMax; as Math.max finds it where the dialect sees
// bits), which is what a slice no index names keeps. { name, start, take(value) }: its variable,
// where it starts, and the statement that takes in a value.
function keptOf(node, glsl, type) {
    if (node.op !== "indexMax") {
        return { "name": "sum", "start": ZERO[type], "take": (value) => `sum += ${value};` };
    }
    return { "name": "largest", "start": smallestOf(glsl, node.output.dtype), "take": (value) => `largest = ${maxOf(glsl, "largest", value, node.output.dtype)};` };
}

// Each result element looks at every index in order and takes in the values of those that name its
// slice (keptOf()), as scatterAdd's does (gather.js). indexMax's too (indexMaxShader).
export function indexAddShader(node, target) {
    const glsl = new Glsl(target);
    const [values, indices] = node.inputs;
    const { dtype } = node.output;
    const [, count, inner] = around(values.shape, node.attrs.axis);
    const { size } = node.attrs;
    const type = glsl.computeOf(dtype);
    const index = rowOf(glsl, indices.dtype, size);
    const kept = keptOf(node, glsl, type);
    const body = [
        `${glsl.index} slice = ${glsl.mod(glsl.div("i", inner), size)};`,
        glsl.code`${glsl.index} first = ${glsl.div("i", size * inner)} * ${count * inner} + ${glsl.mod("i", inner)};`,
        `${type} ${kept.name} = ${kept.start};`,
        `${glsl.loop("p", count)} {`,
        `    ${glsl.computeOf(indices.dtype)} index = input1_at(p);`,
        `    if (${index.valid("index")} && ${index.row("index")} == slice) {`,
        glsl.code`        ${glsl.computeOf(values.dtype)} v = input0_at(first + p * ${inner});`,
        `        ${kept.take(widen(glsl, "v", values.dtype, type))}`,
        "    }",
        "}"
    ];
    return glsl.source({
        "inputs": node.inputs.map((input) => ({ "count": sizeOf(input.shape), "dtype": input.dtype })),
        "count": sizeOf(node.output.shape),
        body,
        "results": [{ "value": round(glsl, kept.name, dtype), dtype }]
    });
}

/** indexMax as indexAdd, its largest kept in place of the sum. */
export const indexMaxShader = indexAddShader;
