// The shaders of argSort (ops/definitions/sort.js) on WebGL: the bitonic network of the WebGPU
// shaders (../../webgpu/shaders/sort.js), with the same strict order of positions, by value in
// argMax's order and then by position, so it gives the stable order. WebGL has no workgroup
// memory: each stage of the network is a draw, a pixel per slot of each row's padded positions,
// which reads the positions the stage before left (in a texture of the kernel's own, as floats,
// exact below 2^24) and x's values at them, and keeps the position its slot gets. The stages
// differ only in their k and j, which are uniforms, so all of them draw three programs: the
// first stage's (whose positions are in their order), the others', and the last, which draws
// the result. In GLSL ES 3.00 floats compare by their bits, as the WebGPU shaders' do (sortKey(),
// which a subnormal number read as 0 in one comparison and not in the next cannot unsettle), and
// NaN is told from them; GLSL ES 1.00 has no bits, and compares with <.

import { sizeOf } from "../../../core/graph/shape.js";
import { around } from "../../../ops/reference/util.js";
import { Glsl, ZERO } from "../glsl/index.js";

// The order's functions (sortKey, sortLess, sortBefore, as in the WebGPU shaders), declared once
// with the stages' uniforms.
function orderFunctions(glsl, type, length, descending) {
    const index = glsl.index;
    const [first, second] = descending ? ["kb", "ka"] : ["ka", "kb"];
    const bits = type === "float" && glsl.version === 2;
    const isNaN = (value) => (bits ? `((floatBitsToUint(${value}) & 0x7fffffffu) > 0x7f800000u)` : "false");
    const key = bits
        ? [
            "highp uint sortKey(float a) {",
            "    highp uint raw = floatBitsToUint(a);",
            "    highp uint bits = (raw & 0x7fffffffu) == 0u ? 0u : raw;",
            "    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;",
            "}",
            ""
        ]
        : [];
    return [
        `uniform highp ${index} sortK;`,
        `uniform highp ${index} sortJ;`,
        "",
        ...key,
        `bool sortLess(${type} a, ${type} b) {`,
        `    return ${type === "float" ? `!${isNaN("a")} && (${isNaN("b")} || ${bits ? "sortKey(a) < sortKey(b)" : "a < b"})` : "a < b"};`,
        "}",
        "",
        `bool sortBefore(${type} ka, ${index} pa, ${type} kb, ${index} pb) {`,
        `    if (pa >= ${glsl.literal(length)} || pb >= ${glsl.literal(length)}) {`,
        "        return pa < pb;",
        "    }",
        `    if (sortLess(${first}, ${second})) {`,
        "        return true;",
        "    }",
        `    if (sortLess(${second}, ${first})) {`,
        "        return false;",
        "    }",
        "    return pa < pb;",
        "}"
    ].join("\n");
}

// The shader of a stage: `first` reads no positions (they are in their order), `last` draws the
// result, a pixel per element of it, where the others draw a pixel per slot.
function stageShader(node, target, { padded, first, last }) {
    const glsl = new Glsl(target);
    const [x] = node.inputs;
    const [outer, length, inner] = around(x.shape, node.attrs.axis);
    const rows = outer * inner;
    const type = glsl.computeOf(x.dtype);
    const index = glsl.index;
    glsl.helper("sortOrder", () => orderFunctions(glsl, type, length, node.attrs.descending));
    // The bit of `value` worth `unit` (a power of two, a uniform), 0 or 1: exact in floats too.
    const bit = (value, unit) => (glsl.version === 2 ? `((${value} / ${unit}) % 2)` : `mod(floor(${value} / ${unit}), 2.0)`);
    const position = (slot) => (first ? slot : `${glsl.version === 2 ? "int" : ""}(input1_at(row * ${glsl.literal(padded)} + ${slot}))`);
    const key = (name, at) => [
        `${type} ${name} = ${ZERO[type]};`,
        `if (${at} < ${glsl.literal(length)}) {`,
        glsl.code`    ${name} = input0_at(start + ${at} * ${inner});`,
        "}"
    ];
    const body = [
        ...(last
            ? [glsl.code`${index} row = ${glsl.div("i", length * inner)} * ${inner} + ${glsl.mod("i", inner)};`, `${index} slot = ${glsl.mod(glsl.div("i", inner), length)};`]
            : [`${index} row = ${glsl.div("i", padded)};`, `${index} slot = ${glsl.mod("i", padded)};`]),
        `${index} lower = slot - ${bit("slot", "sortJ")} * sortJ;`,
        `${index} upper = lower + sortJ;`,
        `bool up = ${bit("lower", "sortK")} == ${glsl.literal(0)};`,
        `${index} pa = ${position("lower")};`,
        `${index} pb = ${position("upper")};`,
        glsl.code`${index} start = ${glsl.div("row", inner)} * ${length * inner} + ${glsl.mod("row", inner)};`,
        ...key("ka", "pa"),
        ...key("kb", "pb"),
        "bool swapped = sortBefore(kb, pb, ka, pa) == up;",
        `${index} kept = slot == lower ? (swapped ? pb : pa) : (swapped ? pa : pb);`
    ];
    return glsl.source({
        "inputs": [{ "count": sizeOf(x.shape), "dtype": x.dtype }, ...(first ? [] : [{ "count": rows * padded, "dtype": "float32" }])],
        "count": last ? sizeOf(node.output.shape) : rows * padded,
        body,
        // A position is of the type int32 is calculated in: an int, or on "webgl" a float.
        "results": [last ? { "value": "kept", "dtype": node.output.dtype } : { "value": glsl.version === 2 ? "float(kept)" : "kept", "dtype": "float32" }]
    });
}

/** argSort's passes on WebGL: { passes, scratch }, a draw per stage of the network. */
export function argSortPasses(node, target) {
    const [x] = node.inputs;
    const [outer, length, inner] = around(x.shape, node.attrs.axis);
    if (length <= 1) {
        const glsl = new Glsl(target);
        const source = glsl.source({ "inputs": [], "count": sizeOf(node.output.shape), "body": [], "results": [{ "value": glsl.literal(0), "dtype": node.output.dtype }] });
        return { "passes": [{ source, "inputs": [], "output": "result" }] };
    }
    const padded = 2 ** Math.ceil(Math.log2(length));
    const stages = [];
    for (let k = 2; k <= padded; k *= 2) {
        for (let j = k / 2; j >= 1; j /= 2) {
            stages.push({ k, j });
        }
    }
    const sources = new Map();
    const sourceOf = (first, last) => {
        const key = `${first} ${last}`;
        if (!sources.has(key)) {
            sources.set(key, stageShader(node, target, { padded, first, last }));
        }
        return sources.get(key);
    };
    const passes = stages.map(({ k, j }, stage) => {
        const first = stage === 0;
        const last = stage === stages.length - 1;
        return {
            "source": sourceOf(first, last),
            "inputs": [0, ...(first ? [] : [`scratch${(stage - 1) % 2}`])],
            "output": last ? "result" : `scratch${stage % 2}`,
            "uniforms": { "sortK": k, "sortJ": j }
        };
    });
    const count = outer * inner * padded;
    return { passes, "scratch": stages.length > 2 ? [{ count }, { count }] : stages.length > 1 ? [{ count }] : [] };
}
