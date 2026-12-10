// How narrow floats and codebooks round, as the parameters that a GPU's rounding functions are
// built from (the "webgpu" backend's in webgpu/wgsl/rounding.js): the limits and rules of a float
// format, and the levels and thresholds of a codebook, derived from the host's own quantizer.
// Nothing here depends on a shading language, so that every GPU backend rounds alike. Also
// bitsOf(), the bits of a float32, which both write exact constants from.

// The bits of a float32.
export const bitsOf = (value) => new Uint32Array(Float32Array.of(value).buffer)[0];

// The parameters of a packed float dtype's format (its `format`: core/dtype/build.js).
export function floatFormat(dtype) {
    const { exponentBits, mantissaBits, infinity, nan } = dtype.format;
    const kind = infinity ? "ieee" : (nan ? "nan" : "plain");
    const bias = 2 ** (exponentBits - 1) - 1;
    const top = 2 ** exponentBits - 1;
    const mantissas = 2 ** mantissaBits;
    // The largest value: IEEE formats reserve the top exponent; formats with a NaN but no
    // infinity (FP8 E4M3) give up only its last pattern; the others use every pattern.
    const max = {
        "ieee": 2 ** (top - 1 - bias) * (2 - 1 / mantissas),
        "nan": 2 ** (top - bias) * (2 - 2 / mantissas),
        "plain": 2 ** (top - bias) * (2 - 1 / mantissas)
    }[kind];
    return {
        mantissaBits,
        "smallestPower": 1 - bias,
        "smallest": 2 ** (1 - bias - mantissaBits),
        max,
        // What NaN becomes, and what happens beyond the largest value.
        "nan": kind === "plain" ? "zero" : "keep",
        "infinity": kind === "ieee" ? "keep" : "saturate",
        "overflow": "saturate"
    };
}

// The rounding of float16 as JavaScript's Float16Array does it: IEEE 754, so numbers beyond the
// largest value overflow to infinity instead of saturating.
export const FLOAT16 = {
    "mantissaBits": 10,
    "smallestPower": -14,
    "smallest": 2 ** -24,
    "max": 65504,
    "nan": "keep",
    "infinity": "keep",
    "overflow": "infinity",
    // Halfway between the largest value and the next power of two: from here on, infinity.
    "threshold": 65520
};

// The rounding of a codebook, derived from the host's own quantizer so that the GPU rounds
// every float32 exactly as the host does: the sorted levels, the smallest float32 at which each
// next level takes over, and what NaN, 0 and -0 become.
export function codebookRounding(dtype) {
    const quantize = (value) => dtype.packed.quantize(Float64Array.of(value))[0];
    const same = (a, b) => Object.is(a, b);
    // Float32 numbers in order: -0 comes just before +0.
    const words = new Uint32Array(1);
    const floats = new Float32Array(words.buffer);
    const toOrder = (value) => {
        floats[0] = value;
        return words[0] >= 0x80000000 ? -(words[0] - 0x80000000) - 1 : words[0];
    };
    const fromOrder = (order) => {
        words[0] = order < 0 ? -(order + 1) + 0x80000000 : order;
        return floats[0];
    };
    // The distinct levels in order, -0 before 0 (a Set would take them for one).
    const levels = [];
    const negativeFirst = (a, b) => Number(Object.is(b, -0)) - Number(Object.is(a, -0));
    for (const level of dtype.levels.map(quantize).sort((a, b) => a - b || negativeFirst(a, b))) {
        if (!levels.some((known) => same(known, level))) {
            levels.push(level);
        }
    }
    const thresholds = [];
    for (let i = 1; i < levels.length; i++) {
        // The first float32 above the previous level that no longer rounds to it.
        let low = toOrder(levels[i - 1]);
        let high = toOrder(levels[i]);
        while (low + 1 < high) {
            const middle = Math.floor((low + high) / 2);
            if (same(quantize(fromOrder(middle)), levels[i - 1])) {
                low = middle;
            } else {
                high = middle;
            }
        }
        thresholds.push(fromOrder(high));
    }
    return { levels, thresholds, "nan": quantize(NaN), "zero": quantize(0), "negativeZero": quantize(-0) };
}
