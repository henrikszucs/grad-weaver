// GLSL functions that round a float32 to a narrow dtype as the host does: to a float format
// (floatRounding) or to the levels of a codebook (tableRounding), built from the parameters of
// ../../gpu/formats.js, as the WGSL ones are (webgpu/wgsl/rounding.js). GLSL ES 3.00 works on the
// bits; GLSL ES 1.00 has none, so it finds the exponent with log2(), corrected with exact powers
// of two (pow2() in numbers.js), and keeps NaN only where the GPU's arithmetic does. Also
// exactFloat(), the exact float32 constants they are written with.

// The bits of a float32.
export const bitsOf = (value) => new Uint32Array(Float32Array.of(value).buffer)[0];

// The largest float32, beyond which a magnitude is infinite.
const LARGEST = 3.4028234663852886e38;

/**
 * An exact float32 constant: from its bits in GLSL ES 3.00 (version 2); in 1.00 as the shortest
 * decimal of its value, which rounds back to it, and only for finite values.
 */
export function exactFloat(value, version) {
    if (version === 2) {
        return `uintBitsToFloat(0x${bitsOf(value).toString(16)}u)`;
    }
    const single = Math.fround(value);
    if (!Number.isFinite(single)) {
        throw new RangeError(`GLSL ES 1.00 has no constant for ${single}.`);
    }
    const text = Object.is(single, -0) ? "-0.0" : String(single);
    const literal = /[.e]/.test(text) ? text : `${text}.0`;
    return single < 0 || Object.is(single, -0) ? `(${literal})` : literal;
}

/**
 * The source of a function `name` that rounds a float32 to a float format, as floatCodec() in
 * core/packed/float.js does (or Float16Array, for float16): to the nearest value, halfway cases
 * to the even mantissa, with the format's rules for NaN, infinity and numbers beyond its range.
 * It calls scaled() and pow2(), and in GLSL ES 1.00 roundEvenF() and infinity() (numbers.js),
 * which values.js adds first.
 */
export function floatRounding(name, format, version) {
    const { mantissaBits, smallestPower, max } = format;
    // x * 2^e, exact: pow2() covers exponents from -126 to 127, so formats with float32's range
    // (bfloat16) scale in two steps, in nested calls that a compiler does not fold together. The
    // half of e, which can be negative, is ((e + 512) / 2) - 256: a negative int is not shifted
    // right, which some drivers do as a uint's (see intToFloat() in numbers.js).
    const wide = mantissaBits - smallestPower > 126;
    if (version === 2) {
        const half = (e) => `(((${e}) + 512) / 2 - 256)`;
        const scaled = (x, e) => (wide ? `scaled(scaled(${x}, ${half(e)}), (${e}) - ${half(e)})` : `scaled(${x}, ${e})`);
        const lines = [
            `float ${name}(float x) {`,
            "    uint bits = floatBitsToUint(x);",
            "    uint sign = bits & 0x80000000u;",
            "    uint magnitude = bits & 0x7fffffffu;",
            "    if (magnitude > 0x7f800000u) {",
            `        return ${format.nan === "keep" ? "x" : "0.0"};`,
            "    }"
        ];
        if (format.overflow === "infinity") {
            lines.push(
                `    if (uintBitsToFloat(magnitude) >= ${exactFloat(format.threshold, 2)}) {`,
                "        return uintBitsToFloat(sign | 0x7f800000u);",
                "    }"
            );
        } else {
            if (format.infinity === "keep") {
                lines.push("    if (magnitude == 0x7f800000u) {", "        return x;", "    }");
            }
            lines.push(`    magnitude = min(magnitude, 0x${bitsOf(max).toString(16)}u);`);
        }
        lines.push(
            `    int power = max(int(magnitude >> 23u) - 127, ${smallestPower});`,
            `    float units = roundEven(${scaled("uintBitsToFloat(magnitude)", `${mantissaBits} - power`)});`,
            `    return uintBitsToFloat(sign | floatBitsToUint(${scaled("units", `power - ${mantissaBits}`)}));`,
            "}"
        );
        return lines.join("\n");
    }
    const f = (value) => exactFloat(value, 1);
    const scaled = (x, e) => (wide ? `scaled(scaled(${x}, floor((${e}) * 0.5)), (${e}) - floor((${e}) * 0.5))` : `scaled(${x}, ${e})`);
    const lines = [
        `float ${name}(float x) {`,
        "    if (x != x) {",
        `        return ${format.nan === "keep" ? "x" : "0.0"};`,
        "    }",
        "    float a = abs(x);"
    ];
    if (format.overflow === "infinity") {
        lines.push(`    if (a >= ${f(format.threshold)}) {`, "        return x > 0.0 ? infinity() : -infinity();", "    }");
    } else {
        if (format.infinity === "keep") {
            lines.push(`    if (a > ${f(LARGEST)}) {`, "        return x;", "    }");
        }
        lines.push(`    a = min(a, ${f(max)});`);
    }
    lines.push(
        "    if (a == 0.0) {",
        "        return x;",
        "    }",
        // log2() is close, not exact: the exponent is corrected to 2^power <= a < 2^(power + 1).
        `    float power = max(floor(log2(a)), ${f(smallestPower)});`,
        `    if (power > ${f(smallestPower)} && pow2(power) > a) {`,
        "        power -= 1.0;",
        "    } else if (power < 127.0 && pow2(power + 1.0) <= a) {",
        "        power += 1.0;",
        "    }",
        `    float units = roundEvenF(${scaled("a", `${f(mantissaBits)} - power`)});`,
        `    float rounded = ${scaled("units", `power - ${f(mantissaBits)}`)};`,
        "    return x < 0.0 ? -rounded : rounded;",
        "}"
    );
    return lines.join("\n");
}

/**
 * The source of a function `name` that rounds a float32 to the nearest level of a codebook, with
 * the thresholds taken from the host's quantizer (codebookRounding() in gpu/formats.js): a binary
 * search over constant arrays in GLSL ES 3.00, a tree of comparisons in 1.00, which has none.
 */
export function tableRounding(name, { levels, thresholds, nan, zero, negativeZero }, version) {
    const f = (value) => exactFloat(value, version);
    const ofNaN = Number.isNaN(nan) ? "x" : f(nan);
    if (version === 2) {
        const lines = [`const float ${name}Levels[${levels.length}] = float[${levels.length}](${levels.map(f).join(", ")});`];
        if (thresholds.length > 0) {
            lines.push(`const float ${name}Thresholds[${thresholds.length}] = float[${thresholds.length}](${thresholds.map(f).join(", ")});`);
        }
        lines.push(
            `float ${name}(float x) {`,
            "    uint bits = floatBitsToUint(x);",
            "    if ((bits & 0x7fffffffu) > 0x7f800000u) {",
            `        return ${ofNaN};`,
            "    }",
            "    if ((bits & 0x7fffffffu) == 0u) {",
            `        return bits != 0u ? ${f(negativeZero)} : ${f(zero)};`,
            "    }",
            "    int low = 0;"
        );
        if (thresholds.length > 0) {
            // How many thresholds lie at or below x: that is the index of its level.
            lines.push(
                `    int high = ${thresholds.length};`,
                "    while (low < high) {",
                "        int middle = (low + high) / 2;",
                `        if (${name}Thresholds[middle] <= x) {`,
                "            low = middle + 1;",
                "        } else {",
                "            high = middle;",
                "        }",
                "    }"
            );
        }
        lines.push(`    return ${name}Levels[low];`, "}");
        return lines.join("\n");
    }
    // Levels `low` to `high`: level k takes over from thresholds[k - 1] on.
    const tree = (low, high, indent) => {
        if (low === high) {
            return [`${indent}return ${f(levels[low])};`];
        }
        const middle = Math.ceil((low + high) / 2);
        return [
            `${indent}if (x < ${f(thresholds[middle - 1])}) {`,
            ...tree(low, middle - 1, `${indent}    `),
            `${indent}}`,
            ...tree(middle, high, indent)
        ];
    };
    // -0 is told from 0 by 1 / x, where the GPU keeps infinities.
    const ofZero = Object.is(zero, negativeZero) ? f(zero) : `(1.0 / x < 0.0 ? ${f(negativeZero)} : ${f(zero)})`;
    return [
        `float ${name}(float x) {`,
        "    if (x != x) {",
        `        return ${ofNaN};`,
        "    }",
        "    if (x == 0.0) {",
        `        return ${ofZero};`,
        "    }",
        ...tree(0, levels.length - 1, "    "),
        "}"
    ].join("\n");
}
