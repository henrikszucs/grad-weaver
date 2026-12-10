// The shader of resample (ops/definitions/resample.js) on WebGL: each result element walks its
// slots of the table of taps (definitions/resample-taps.js, gpuTable()), a constant of the kernel
// that the plan writes to a texture once, and sums weight times input in the type the result is
// calculated in, rounded once as it is stored. The table is made on the host, in doubles, so the
// GPU multiplies by the numbers the host does. Nearest copies its element as stored, and its
// transpose adds. A value is seen as [outer, along, inner] around the axis, as the reference
// kernel sees it.

import { sizeOf } from "../../../core/graph/shape.js";
import { gpuTable, methodOf, tapsOfNode } from "../../../ops/definitions/resample-taps.js";
import { around } from "../../../ops/reference/util.js";
import { Glsl, round, widen, ZERO } from "../glsl/index.js";

export function resampleShader(node, target) {
    const glsl = new Glsl(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const table = tapsOfNode(x.shape, node.attrs, dtype);
    const { count, taps } = table;
    const [, length, inner] = around(x.shape, node.attrs.axis);
    const nearest = methodOf(node.attrs.method) === "nearest";
    const copy = nearest && !node.attrs.transposed;
    // A position of the table (a float) as an index.
    const position = (value) => (glsl.version === 2 ? `int(${value})` : value);
    const body = [
        glsl.code`${glsl.index} slots = ${glsl.mod(glsl.div("i", inner), count)} * ${2 * taps};`,
        glsl.code`${glsl.index} first = ${glsl.div("i", count * inner)} * ${length * inner} + ${glsl.mod("i", inner)};`
    ];
    let results;
    if (copy) {
        body.push(glsl.code`${glsl.computeOf(glsl.moved)} result = input0_at(first + ${position("input1_at(slots)")} * ${inner});`);
        results = [{ "value": "result", "dtype": glsl.moved }];
    } else {
        const type = glsl.computeOf(dtype);
        body.push(
            `${type} sum = ${ZERO[type]};`,
            `${glsl.loop("t", taps)} {`,
            glsl.code`    float index = input1_at(slots + t * ${2});`,
            "    if (index < 0.0) {",
            "        break;",
            "    }",
            glsl.code`    ${glsl.computeOf(x.dtype)} v = input0_at(first + ${position("index")} * ${inner});`,
            ...(nearest
                ? [`    sum += ${widen(glsl, "v", x.dtype, type)};`]
                : [glsl.code`    float w = input1_at(slots + t * ${2} + ${1});`, `    sum += w * ${widen(glsl, "v", x.dtype, type)};`]),
            "}"
        );
        results = [{ "value": round(glsl, "sum", dtype), dtype }];
    }
    const source = glsl.source({
        "inputs": [{ "count": sizeOf(x.shape), "dtype": copy ? glsl.moved : x.dtype }, { "count": 2 * count * taps, "dtype": "float32" }],
        "count": sizeOf(node.output.shape),
        body,
        results
    });
    return { source, "constants": [{ "values": gpuTable(table), "dtype": "float32" }] };
}
