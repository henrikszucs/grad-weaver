// The shaders of gather (rows of a table picked by integer indices) and scatterAdd (rows added up
// into a table), each the gradient of the other (ops/definitions/gather.js), and of randomUniform
// (Philox4x32-10, as on the host: core/random.js), on WebGL. Indices are ints or uints in GLSL ES
// 3.00 and whole floats in 1.00, where the device holds an int32 index as the float nearest to
// it, exact for every row of a table it can hold (indices.js). randomUniform needs 32-bit
// integers, which only "webgl2" has.

import { castValues } from "../../../core/dtype/index.js";
import { sizeOf } from "../../../core/graph/shape.js";
import { hashString } from "../../../core/random.js";
import { toTexels } from "../dtypes.js";
import { exactFloat, Glsl, round, widen, ZERO } from "../glsl/index.js";

// The row an index of a dtype names: whether it names one, and the row as an index. indexSelect
// and indexAdd use it too (pick.js), for slices.
export function rowOf(glsl, indexDType, rows) {
    switch (glsl.computeOf(indexDType)) {
        case "int":
            return { "valid": (index) => `(${index} >= 0 && ${index} < ${rows})`, "row": (index) => index };
        case "uint":
            return { "valid": (index) => `(${index} < ${rows}u)`, "row": (index) => `int(${index})` };
        default:
            return { "valid": (index) => `(${index} >= 0.0 && ${index} < ${rows}.0)`, "row": (index) => index };
    }
}

// A value of a dtype as Glsl.moved holds it, as a literal: a word, or a float.
export function movedLiteral(glsl, value, dtype) {
    const [held] = toTexels(castValues(Float64Array.of(value), dtype), dtype, glsl.target.texels === "words" ? "words" : "floats");
    return glsl.target.texels === "words" ? `${held}u` : exactFloat(held, 1);
}

// Each result element copies its element of the row its index names, as stored. A bad index
// gives zeros: the value of the dtype nearest to 0, as on the host (a codebook may lack 0).
export function gatherShader(node, target) {
    const glsl = new Glsl(target);
    const [x, indices] = node.inputs;
    const width = sizeOf(x.shape.slice(1));
    const index = rowOf(glsl, indices.dtype, x.shape[0]);
    const body = [
        `${glsl.computeOf(indices.dtype)} index = input1_at(${glsl.div("i", width)});`,
        `${glsl.computeOf(glsl.moved)} result = ${movedLiteral(glsl, 0, node.output.dtype)};`,
        `if (${index.valid("index")}) {`,
        glsl.code`    result = input0_at(${index.row("index")} * ${width} + ${glsl.mod("i", width)});`,
        "}"
    ];
    return glsl.source({
        "inputs": [{ "count": sizeOf(x.shape), "dtype": glsl.moved }, { "count": sizeOf(indices.shape), "dtype": indices.dtype }],
        "count": sizeOf(node.output.shape),
        body,
        "results": [{ "value": "result", "dtype": glsl.moved }]
    });
}

// Each result element looks at every index in order and adds the values of those that name its
// row. Simple, and exact for integers, but its work grows with rows times indices: fine for
// small tables, slow for large vocabularies, as WebGPU's (webgpu/shaders/gather.js).
export function scatterAddShader(node, target) {
    const glsl = new Glsl(target);
    const [indices, values] = node.inputs;
    const { dtype } = node.output;
    const width = sizeOf(values.shape.slice(indices.shape.length));
    const type = glsl.computeOf(dtype);
    const index = rowOf(glsl, indices.dtype, node.attrs.rows);
    const body = [
        `${glsl.index} row = ${glsl.div("i", width)};`,
        `${glsl.index} column = ${glsl.mod("i", width)};`,
        `${type} sum = ${ZERO[type]};`,
        `${glsl.loop("p", sizeOf(indices.shape))} {`,
        `    ${glsl.computeOf(indices.dtype)} index = input0_at(p);`,
        `    if (${index.valid("index")} && ${index.row("index")} == row) {`,
        glsl.code`        ${glsl.computeOf(values.dtype)} v = input1_at(p * ${width} + column);`,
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

// Philox4x32-10, as philox() in core/random.js computes it, from 16-bit halves as the WGSL shader
// does (webgpu/shaders/random.js), though GLSL ES 3.00 has umulExtended(): its high half is
// what the 16-bit products make exactly, wherever a driver lacks it.
const PHILOX = [
    "uint mulHigh(uint a, uint b) {",
    "    uint a0 = a & 0xffffu;",
    "    uint a1 = a >> 16u;",
    "    uint b0 = b & 0xffffu;",
    "    uint b1 = b >> 16u;",
    "    uint low = a0 * b0;",
    "    uint cross0 = a0 * b1;",
    "    uint cross1 = a1 * b0;",
    "    uint carry = ((low >> 16u) + (cross0 & 0xffffu) + (cross1 & 0xffffu)) >> 16u;",
    "    return a1 * b1 + (cross0 >> 16u) + (cross1 >> 16u) + carry;",
    "}",
    "uvec4 philox(uvec4 counter, uvec2 key) {",
    "    uvec4 c = counter;",
    "    uvec2 k = key;",
    "    for (int r = 0; r < 10; r++) {",
    "        if (r > 0) {",
    "            k += uvec2(0x9e3779b9u, 0xbb67ae85u);",
    "        }",
    "        uint high0 = mulHigh(0xd2511f53u, c.x);",
    "        uint low0 = 0xd2511f53u * c.x;",
    "        uint high1 = mulHigh(0xcd9e8d57u, c.z);",
    "        uint low1 = 0xcd9e8d57u * c.z;",
    "        c = uvec4(high1 ^ c.y ^ k.x, low1, high0 ^ c.w ^ k.y, low0);",
    "    }",
    "    return c;",
    "}"
].join("\n");

// One pixel per element, which computes its block (see ops/definitions/random.js): the top 24
// bits of its word, times 2^-24, which float32 holds exactly. GLSL ES 3.00 only.
export function randomUniformShader(node, target) {
    const glsl = new Glsl(target);
    const { seed, stream } = node.attrs;
    glsl.helper("philox", () => PHILOX);
    const body = [
        `uvec4 words = philox(uvec4(uint(i) / 4u, 0u, input0_at(0), 0u), uvec2(${seed}u, ${hashString(stream)}u));`,
        "float value = float(words[3 - i % 4] >> 8u) * 5.9604644775390625e-8;"
    ];
    return glsl.source({
        "inputs": [{ "count": 1, "dtype": node.inputs[0].dtype }],
        "count": sizeOf(node.output.shape),
        body,
        "results": [{ "value": "value", "dtype": node.output.dtype }]
    });
}
