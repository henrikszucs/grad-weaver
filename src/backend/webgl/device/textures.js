// How a WebGL device holds values: one value per texel of a two-dimensional texture, the flat
// index folded into rows of a power-of-two width, so that an index splits into a column and a row
// exactly (also in the float arithmetic of GLSL ES 1.00). What a texel holds is the device's
// `texels`, by what its context can render to:
// - "words":  "webgl2". R32UI, one 32-bit word: the bits of a float32, of an integer, a bool's 0
//             or 1, as a WebGPU buffer holds them, so that memory is not typed.
// - "floats": "webgl", where WebGL 1 renders to float textures. RGBA float, the value in red
//             (WebGL 1 renders to no one-channel float format).
// - "bytes":  "webgl", where it does not (or `{ texels: "bytes" }` asks for it). RGBA8, the four
//             bytes of a float32 value, which shaders decode and encode (glsl/texels.js).
// - "words4": "webgl2", a kernel's own texture of four values per texel (scratchLayout
//             { packed: true }): RGBA32UI, four words. ("webgl"'s floats hold four already.)
// A buffer of the device is { texture, texels, width, height, count }.

// The exponent of a texture's width, a power of two (which Math.log2 alone need not give whole).
export const log2 = (value) => Math.round(Math.log2(value));

/**
 * The size of the texture that holds `count` values: as square as the width, a power of two of
 * at most `maxTextureSize` (itself a power of two), allows.
 */
export function textureLayout(count, maxTextureSize) {
    const side = Math.ceil(Math.sqrt(Math.max(count, 1)));
    const width = Math.min(maxTextureSize, 2 ** Math.ceil(Math.log2(side)));
    return { width, "height": Math.max(1, Math.ceil(count / width)) };
}

// Each kind of texel: the bytes a value takes on the device, and the components per texel that
// transfers carry (an upload's and a read's typed array).
const TEXELS = {
    "words": { "bytes": 4, "components": 1, "array": Uint32Array },
    "floats": { "bytes": 16, "components": 4, "array": Float32Array },
    "bytes": { "bytes": 4, "components": 4, "array": Uint8Array },
    "words4": { "bytes": 16, "components": 4, "array": Uint32Array }
};

// The bytes a value takes in a texture of a kind of texels.
export const bytesPerValue = (texels) => TEXELS[texels].bytes;

// The WebGL formats of a kind of texels: the texture's internal format, and the format and
// type of what is uploaded into it.
function formatsOf(gl, texels) {
    if (texels === "words") {
        return { "internal": gl.R32UI, "format": gl.RED_INTEGER, "type": gl.UNSIGNED_INT };
    }
    if (texels === "words4") {
        return { "internal": gl.RGBA32UI, "format": gl.RGBA_INTEGER, "type": gl.UNSIGNED_INT };
    }
    return { "internal": gl.RGBA, "format": gl.RGBA, "type": texels === "bytes" ? gl.UNSIGNED_BYTE : gl.FLOAT };
}

// A texture of `width` x `height` texels of a kind, its contents undefined.
function createTexture(gl, texels, width, height) {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    // Read texel by texel: no filtering, and no mipmaps, which a texture needs to be complete.
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const { internal, format, type } = formatsOf(gl, texels);
    if (texels === "words" || texels === "words4") {
        gl.texStorage2D(gl.TEXTURE_2D, 1, internal, width, height);
    } else {
        gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, null);
    }
    return texture;
}

// GLSL ES 1.00 holds indices in floats, exact below 2^24: no tensor of "webgl" is larger.
const LARGEST_WEBGL1 = 2 ** 24;

/**
 * The texture a buffer of a device of `target` (WebGlDevice.target) for `byteLength` bytes takes:
 * { texels, count, width, height, bytes }, the bytes its texture takes; or { refused }, why no
 * texture holds it (what to do instead, for the error's message). `layout`: { packed: true } for
 * a kernel's scratch memory of four values a texel (on "webgl2" RGBA32UI; WebGL 1's float
 * textures hold four already), `count` then its texels.
 */
export function planTexture(target, byteLength, layout = {}) {
    const { version, maxTextureSize } = target;
    const texels = layout.packed && target.texels === "words" ? "words4" : target.texels;
    const count = Math.ceil(byteLength / bytesPerValue(texels));
    const { width, height } = textureLayout(count, maxTextureSize);
    const amount = count.toLocaleString("en");
    if (version === 1 && count > LARGEST_WEBGL1) {
        return { "refused": `${amount} values are more than a tensor of "webgl" holds, 2^24 (16,777,216): GLSL ES 1.00 counts in float32. Use "webgl2" or "webgpu", a smaller batch, or "wasm"` };
    }
    if (height > maxTextureSize) {
        return { "refused": `${amount} texels are more than a texture of this GPU holds, ${maxTextureSize} x ${maxTextureSize} (${(maxTextureSize ** 2).toLocaleString("en")}). Use a smaller batch, "webgpu", or "wasm"` };
    }
    return { texels, count, width, height, "bytes": width * height * bytesPerValue(texels) };
}

// A buffer { texture, texels, width, height, count } of a texture planTexture() planned.
export function allocateTexture(gl, { texels, count, width, height }) {
    return { "texture": createTexture(gl, texels, width, height), texels, width, height, count };
}

/**
 * The data that uploads values into texels of a kind: `values` as the device holds them (a
 * Uint32Array of words, or a Float32Array of floats), in the components of each texel.
 */
export function texelData(values, texels) {
    const { components, array } = TEXELS[texels];
    if (components === 1) {
        return values;
    }
    if (texels === "bytes") {
        return new Uint8Array(values.buffer, values.byteOffset, values.length * 4);
    }
    // A plain loop: a third of the time of forEach() and its callback, on every write.
    const data = new array(values.length * components);
    for (let index = 0, at = 0; index < values.length; index++, at += components) {
        data[at] = values[index];
    }
    return data;
}

// Uploads texel data (texelData()) of `count` values into a buffer's texture: the full rows, then
// the last, partial one.
export function uploadTexels(gl, texels, { texture, width }, data, count) {
    const { components } = TEXELS[texels];
    const { format, type } = formatsOf(gl, texels);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const rows = Math.floor(count / width);
    if (rows > 0) {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, rows, format, type, data.subarray(0, rows * width * components));
    }
    const rest = count - rows * width;
    if (rest > 0) {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, rows, rest, 1, format, type, data.subarray(rows * width * components, count * components));
    }
}

/**
 * How texels of a kind are read back: { format, type, array, components }, for readPixels. Words
 * are read as RGBA_INTEGER, which every integer framebuffer can be read as, unless the
 * implementation reads RED_INTEGER (`red`); floats and bytes as RGBA, which every framebuffer of
 * them can.
 */
export function readFormatOf(gl, texels, red = false) {
    if (texels === "words") {
        return { "format": red ? gl.RED_INTEGER : gl.RGBA_INTEGER, "type": gl.UNSIGNED_INT, "array": Uint32Array, "components": red ? 1 : 4 };
    }
    const bytes = texels === "bytes";
    return { "format": gl.RGBA, "type": bytes ? gl.UNSIGNED_BYTE : gl.FLOAT, "array": bytes ? Uint8Array : Float32Array, "components": 4 };
}

/**
 * The first `count` values of texels read back with `components` components each: the first
 * component of each, or, for bytes, the float32 value that a texel's four bytes are.
 */
export function valuesOf(pixels, components, count) {
    if (pixels instanceof Uint8Array) {
        return new Float32Array(pixels.buffer.slice(pixels.byteOffset, pixels.byteOffset + count * 4));
    }
    if (components === 1) {
        return pixels.slice(0, count);
    }
    const values = new pixels.constructor(count);
    for (let index = 0; index < count; index++) {
        values[index] = pixels[index * components];
    }
    return values;
}
