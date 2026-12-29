// WGSL functions that round a float32 to a narrow dtype exactly as the host does: to a float
// format (floatRounding) or to the levels of a codebook (tableRounding). Shader.round() adds
// them to a shader, built from the parameters that dtypes.js finds for each dtype. Also exactF32(),
// which exact float32 constants in WGSL are written with (from their bits: gpu/formats.js).

import { bitsOf } from "../../gpu/formats.js";

// An exact float32 constant, as WGSL source.
export function exactF32(value) {
    return `bitcast<f32>(0x${bitsOf(value).toString(16)}u)`;
}

// A WGSL function that rounds a float32 to a float format, as floatCodec() in core/packed/float.js
// does (or as Float16Array does, for float16): to the nearest value, halfway cases to the even
// mantissa, with the format's rules for NaN, infinity and numbers beyond its range.
export function floatRounding(name, format) {
    const { mantissaBits, smallestPower, max } = format;
    // x * 2^exponent, exact. WGSL promises ldexp only for exponents from -126 to 128; formats
    // with float32's range (bfloat16) need more, so they scale in two steps.
    const wide = mantissaBits - smallestPower > 120;
    const scaled = (x, exponent) => (wide ? `ldexp(ldexp(${x}, (${exponent}) / 2), (${exponent}) - (${exponent}) / 2)` : `ldexp(${x}, ${exponent})`);
    const lines = [
        `fn ${name}(x: f32) -> f32 {`,
        "    let bits = bitcast<u32>(x);",
        "    let sign = bits & 0x80000000u;",
        "    var magnitude = bits & 0x7fffffffu;",
        // NaN stays NaN (the input's own, made quiet: WGSL refuses a NaN constant), or becomes 0.
        // Quiet, its top mantissa bit is set, so that the top half of its bits, which is what
        // "vulkan" and "cuda" store of a bfloat16, is a NaN too: a NaN whose payload was in the
        // low half alone had been stored as an infinity.
        "    if (magnitude > 0x7f800000u) {",
        `        return ${format.nan === "keep" ? "bitcast<f32>(bits | 0x400000u)" : "0.0"};`,
        "    }"
    ];
    if (format.overflow === "infinity") {
        lines.push(
            `    if (bitcast<f32>(magnitude) >= ${exactF32(format.threshold)}) {`,
            "        return bitcast<f32>(sign | 0x7f800000u);",
            "    }"
        );
    } else {
        if (format.infinity === "keep") {
            lines.push("    if (magnitude == 0x7f800000u) {", "        return x;", "    }");
        }
        // Beyond the largest value: saturate. The bits of non-negative floats are in order.
        lines.push(`    magnitude = min(magnitude, 0x${bitsOf(max).toString(16)}u);`);
    }
    if (smallestPower === -126 && mantissaBits < 23) {
        // float32's exponents (bfloat16): the nearest value, ties to even, on the bits, which have
        // the format's steps in their low bits, subnormal numbers too (a carry goes into the
        // exponent). As exact as the scaled round() below and some 40 instructions fewer: that
        // rounding took most of the time of the kernels that store bfloat16.
        const drop = 23 - mantissaBits;
        lines.push(
            `    let rounded = (magnitude + ${2 ** (drop - 1) - 1}u + ((magnitude >> ${drop}u) & 1u)) & 0x${(0xffffffff << drop >>> 0).toString(16)}u;`,
            "    return bitcast<f32>(sign | rounded);",
            "}"
        );
        return lines.join("\n");
    }
    lines.push(
        `    let power = max(i32(magnitude >> 23u) - 127, ${smallestPower});`,
        "    let magnitudeValue = bitcast<f32>(magnitude);",
        `    let units = round(${scaled("magnitudeValue", `${mantissaBits} - power`)});`,
        `    return bitcast<f32>(sign | bitcast<u32>(${scaled("units", `power - ${mantissaBits}`)}));`,
        "}"
    );
    return lines.join("\n");
}

// The bits of float32 values as a WGSL table of u32 at module scope, which a shader reads with
// bitcast<f32>(): a table of bitcast<f32>() values would be valid WGSL too, but Firefox's
// compiler (naga) does not evaluate bitcast in the constant expression that initializes it.
const bitsTable = (name, values) => `var<private> ${name}: array<u32, ${values.length}> = array<u32, ${values.length}>(${values.map((value) => `0x${bitsOf(value).toString(16)}u`).join(", ")});`;

// A WGSL function that rounds a float32 to the nearest level of a codebook, with thresholds
// taken from the host's quantizer (see codebookRounding() in backend/gpu/formats.js).
export function tableRounding(name, { levels, thresholds, nan, zero, negativeZero }) {
    const lines = [bitsTable(`${name}Levels`, levels)];
    if (thresholds.length > 0) {
        lines.push(bitsTable(`${name}Thresholds`, thresholds));
    }
    lines.push(
        `fn ${name}(x: f32) -> f32 {`,
        "    let bits = bitcast<u32>(x);",
        "    if ((bits & 0x7fffffffu) > 0x7f800000u) {",
        `        return ${exactF32(nan)};`,
        "    }",
        "    if ((bits & 0x7fffffffu) == 0u) {",
        `        return select(${exactF32(zero)}, ${exactF32(negativeZero)}, bits != 0u);`,
        "    }",
        "    var low = 0u;"
    );
    if (thresholds.length > 0) {
        // How many thresholds lie at or below x: that is the index of its level.
        lines.push(
            `    var high = ${thresholds.length}u;`,
            "    loop {",
            "        if (low >= high) {",
            "            break;",
            "        }",
            "        let middle = (low + high) / 2u;",
            `        if (bitcast<f32>(${name}Thresholds[middle]) <= x) {`,
            "            low = middle + 1u;",
            "        } else {",
            "            high = middle;",
            "        }",
            "    }"
        );
    }
    lines.push(`    return bitcast<f32>(${name}Levels[low]);`, "}");
    return lines.join("\n");
}
