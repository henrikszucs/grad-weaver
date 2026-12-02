// How shaders read and write the texels of a device's textures (device/textures.js), by what a
// texel holds (the device's `texels`): fetching the texel of an index, decoding it into the GLSL
// type a dtype is calculated in, and encoding a result. "words" (GLSL ES 3.00): a uint texel,
// whose word is a float's bits, an int's or a uint. "floats" (GLSL ES 1.00): an RGBA float texel,
// the value in red. "bytes" (GLSL ES 1.00): an RGBA8 texel, the four bytes of a float32, which
// decodeFloat() and encodeFloat() of numbers.js turn into the float and back.

const log2 = (value) => Math.round(Math.log2(value));

// The sampler type of the textures, and the type of an output, as GLSL ES 3.00 declares them.
export const samplerOf = (texels) => (texels === "words" ? "usampler2D" : "sampler2D");
export const outputTypeOf = (texels) => (texels === "words" ? "uvec4" : "vec4");

// A texel of zeros, written where a pixel holds no element (as bytes, the float 0).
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

// The value of a texel (an expression of it), as the type `type` it is calculated in, in a Glsl.
export function decodeTexel(glsl, texel, type) {
    switch (glsl.target.texels) {
        case "words":
            return { "float": `uintBitsToFloat(${texel}.r)`, "int": `int(${texel}.r)`, "uint": `${texel}.r` }[type];
        case "bytes":
            return `${glsl.use("decodeFloat")}(${texel})`;
        default:
            return `${texel}.r`;
    }
}

// A value calculated as `type`, as a texel holds it, in a Glsl.
export function encodeTexel(glsl, value, type) {
    switch (glsl.target.texels) {
        case "words": {
            const word = { "float": `floatBitsToUint(${value})`, "int": `uint(${value})`, "uint": value }[type];
            return `uvec4(${word}, 0u, 0u, 0u)`;
        }
        case "bytes":
            return `${glsl.use("encodeFloat")}(${value})`;
        default:
            return `vec4(${value}, 0.0, 0.0, 0.0)`;
    }
}

// Four float32 values of a packed texel (scratchLayout { packed: true }), as a vec4: four words,
// or four floats. Bytes hold one value a texel, and are never packed.
export function decodeTexel4(glsl, texel) {
    if (glsl.target.texels === "bytes") {
        throw new Error("A texture of bytes holds one value a texel: it cannot be packed.");
    }
    return glsl.target.texels === "words" ? `uintBitsToFloat(${texel})` : texel;
}

// A vec4 of float32 values, as a packed texel holds them.
export function encodeTexel4(glsl, value) {
    return glsl.target.texels === "words" ? `floatBitsToUint(${value})` : value;
}

// A texel as it is, to be written to another texture (a copy): bytes are written as k + 0.25,
// as encodeFloat() writes them, so that any GPU stores them as they were.
export function copyTexel(texels, texel) {
    return texels === "bytes" ? `((floor(${texel} * 255.0 + 0.5) + 0.25) / 255.0)` : texel;
}
