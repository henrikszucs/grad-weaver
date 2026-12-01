// How shaders read and write the texels of a device's textures (device/textures.js), by what a
// texel holds (the device's `texels`): fetching the texel of an index, decoding it into the GLSL
// type a dtype is calculated in, and encoding a result. "words" (GLSL ES 3.00): a uint texel,
// whose word is a float's bits, an int's or a uint. "floats" (GLSL ES 1.00): an RGBA float texel,
// the value in red.

const log2 = (value) => Math.round(Math.log2(value));

// The sampler type of the textures, and the type of an output, as GLSL ES 3.00 declares them.
export const samplerOf = (texels) => (texels === "words" ? "usampler2D" : "sampler2D");
export const outputTypeOf = (texels) => (texels === "words" ? "uvec4" : "vec4");

// A texel of zeros, written where a pixel holds no element.
export const zeroTexel = (texels) => (texels === "words" ? "uvec4(0u)" : "vec4(0.0)");

/**
 * The texel at index `i` (the shader's variable) of a texture of `width` x `height` texels, as
 * its sampler gives it: by texelFetch() in GLSL ES 3.00 (version 2); in 1.00 at the texel's
 * center, which a width of a power of two places exactly.
 */
export function fetchTexel(version, sampler, width, height) {
    if (version === 2) {
        const column = width === 1 ? "0" : `i & ${width - 1}`;
        const row = width === 1 ? "i" : `i >> ${log2(width)}`;
        return `texelFetch(${sampler}, ivec2(${column}, ${row}), 0)`;
    }
    const w = `${width}.0`;
    return `texture2D(${sampler}, vec2((i - floor(i / ${w}) * ${w} + 0.5) / ${w}, (floor(i / ${w}) + 0.5) / ${height}.0))`;
}

// The value of a texel (an expression of it), as the type `type` it is calculated in.
export function decodeTexel(texels, texel, type) {
    if (texels === "words") {
        return { "float": `uintBitsToFloat(${texel}.r)`, "int": `int(${texel}.r)`, "uint": `${texel}.r` }[type];
    }
    return `${texel}.r`;
}

// A value calculated as `type`, as a texel holds it.
export function encodeTexel(texels, value, type) {
    if (texels === "words") {
        const word = { "float": `floatBitsToUint(${value})`, "int": `uint(${value})`, "uint": value }[type];
        return `uvec4(${word}, 0u, 0u, 0u)`;
    }
    return `vec4(${value}, 0.0, 0.0, 0.0)`;
}
