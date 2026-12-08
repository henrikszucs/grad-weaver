// sin and cos in WGSL, as math.js's functions are added to a shader (Shader.math()): of |x| below
// TRIG_LARGE by Cephes' reduction (TRIG in gpu/math.js), above it by the exact one of
// gpu/trig.js (reducedF32), then by the polynomials of TRIG. NaN for NaN and the infinities.

import { cosineOf, literal, reduced, sineOf, TRIG } from "../../gpu/math.js";
import { reductionLines, TRIG_LARGE } from "../../gpu/trig.js";

// What gpu/trig.js writes reducedF32 with.
const DIALECT = {
    "head": "fn reducedF32(a: f32) -> vec2<f32> {",
    "constant": (name, expression) => `    let ${name} = ${expression};`,
    "variable": (name, expression) => `    var ${name} = ${expression};`,
    "select": (condition, then, otherwise) => `select(${otherwise}, ${then}, ${condition})`,
    "pow2": (e) => `ldexp(1.0f, i32(${e}))`,
    "vector": (r, q) => `vec2<f32>(${r}, ${q})`,
    "split": [
        "    let bits = bitcast<u32>(a);",
        "    let m = f32((bits & 0x7fffffu) | 0x800000u);",
        "    let e = f32(i32(bits >> 23u) - 150i);"
    ]
};

// sin(x), or cos(x) where `cosine`; reducedF32 with it.
export const TRIG_F32 = [
    ...reductionLines(DIALECT),
    "",
    "fn trigF32(x: f32, cosine: bool) -> f32 {",
    "    let bits = bitcast<u32>(x);",
    "    if ((bits & 0x7fffffffu) >= 0x7f800000u) {",
    "        return bitcast<f32>(0x7fc00000u | (bits & 0u));",
    "    }",
    "    let a = bitcast<f32>(bits & 0x7fffffffu);",
    "    var r: f32;",
    "    var quadrant: u32;",
    `    if (a < ${literal(TRIG_LARGE)}) {`,
    `        var j = u32(a * ${literal(TRIG.octants)});`,
    "        j = j + (j & 1u);",
    `        r = ${reduced("a", "f32(j)")};`,
    "        quadrant = j >> 1u;",
    "    } else {",
    "        let reduction = reducedF32(a);",
    "        r = reduction.x;",
    "        quadrant = u32(reduction.y);",
    "    }",
    "    quadrant = quadrant + select(0u, 1u, cosine);",
    "    let z = r * r;",
    `    var t = select(${sineOf("r", "z")}, ${cosineOf("z")}, (quadrant & 1u) == 1u);`,
    "    if ((quadrant & 2u) != 0u) {",
    "        t = -t;",
    "    }",
    "    return select(t, -t, !cosine && (bits & 0x80000000u) != 0u);",
    "}"
].join("\n");
