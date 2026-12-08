// sin and cos in GLSL ES 3.00 (key 2) and 1.00 (key 1), as the WGSL ones (webgpu/wgsl/trig.js):
// below TRIG_LARGE by Cephes' reduction (TRIG in gpu/math.js), above it by the exact one of
// gpu/trig.js (reducedF32), whose m and e GLSL ES 1.00 finds with log2(), corrected with exact
// powers of two, as encodeFloat() does (numbers.js). NaN for NaN and the infinities where the
// bits show them (GLSL ES 3.00).

import { cosineOf, literal, reduced, sineOf, TRIG } from "../../gpu/math.js";
import { reductionLines, TRIG_LARGE } from "../../gpu/trig.js";

// What gpu/trig.js writes reducedF32 with, in each version.
function dialect(version) {
    const words = version === 2;
    return {
        "head": "vec2 reducedF32(float a) {",
        "constant": (name, expression) => `    float ${name} = ${expression};`,
        "variable": (name, expression) => `    float ${name} = ${expression};`,
        "select": (condition, then, otherwise) => `(${condition} ? ${then} : ${otherwise})`,
        "pow2": (e) => (words ? `pow2(int(${e}))` : `pow2(${e})`),
        "vector": (r, q) => `vec2(${r}, ${q})`,
        "split": words ? [
            "    uint bits = floatBitsToUint(a);",
            "    float m = float((bits & 0x7fffffu) | 0x800000u);",
            "    float e = float(int(bits >> 23u) - 150);"
        ] : [
            "    float e = clamp(floor(log2(a)), 13.0, 127.0);",
            "    if (pow2(e) > a) {",
            "        e -= 1.0;",
            "    } else if (e < 127.0 && pow2(e + 1.0) <= a) {",
            "        e += 1.0;",
            "    }",
            "    float m = scaled(a, 23.0 - e);",
            "    e -= 23.0;"
        ]
    };
}

function trig(version) {
    const words = version === 2;
    return [
        ...reductionLines(dialect(version)),
        "",
        "float trigF32(float x, bool cosine) {",
        ...(words ? [
            "    uint bits = floatBitsToUint(x);",
            "    if ((bits & 0x7fffffffu) >= 0x7f800000u) {",
            "        return uintBitsToFloat(0x7fc00000u);",
            "    }"
        ] : []),
        "    float a = abs(x);",
        "    float r;",
        "    float quadrant;",
        `    if (a < ${literal(TRIG_LARGE)}) {`,
        `        float j = floor(a * ${literal(TRIG.octants)});`,
        "        j += j - 2.0 * floor(j * 0.5);",
        `        r = ${reduced("a", "j")};`,
        "        quadrant = j * 0.5;",
        "    } else {",
        "        vec2 reduction = reducedF32(a);",
        "        r = reduction.x;",
        "        quadrant = reduction.y;",
        "    }",
        "    quadrant += cosine ? 1.0 : 0.0;",
        "    quadrant -= 4.0 * floor(quadrant * 0.25);",
        "    float z = r * r;",
        `    float t = quadrant == 1.0 || quadrant == 3.0 ? ${cosineOf("z")} : ${sineOf("r", "z")};`,
        "    if (quadrant >= 2.0) {",
        "        t = -t;",
        "    }",
        `    return !cosine && ${words ? "(bits & 0x80000000u) != 0u" : "x < 0.0"} ? -t : t;`,
        "}"
    ].join("\n");
}

export const TRIG_F32 = { "needs": ["pow2", "scaled"], "2": trig(2), "1": trig(1) };
