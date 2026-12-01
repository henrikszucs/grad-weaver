// How a WebGL device holds values: one value per texel of a two-dimensional texture, the flat
// index folded into rows of a power-of-two width, so that an index splits into a column and a row
// exactly (also in the float arithmetic of GLSL ES 1.00). "webgl2" textures are R32F; WebGL 1
// renders to no one-channel float format, so "webgl" textures are RGBA, of which the red channel
// holds the value. A buffer of the device is { texture, width, height, count }.

/**
 * The size of the texture that holds `count` values: as square as the width, a power of two of
 * at most `maxTextureSize` (itself a power of two), allows.
 */
export function textureLayout(count, maxTextureSize) {
    const side = Math.ceil(Math.sqrt(Math.max(count, 1)));
    const width = Math.min(maxTextureSize, 2 ** Math.ceil(Math.log2(side)));
    return { width, "height": Math.max(1, Math.ceil(count / width)) };
}

// The channels of a texel, by WebGL version.
const CHANNELS = { "2": 1, "1": 4 };

// The bytes a value takes in a texture of a WebGL version: a float32 texel, or four of them.
export const bytesPerValue = (version) => 4 * CHANNELS[version];

// A texture of float texels of `width` x `height`, its contents undefined.
export function createTexture(gl, version, width, height) {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    // Read texel by texel: no filtering, and no mipmaps, which a texture needs to be complete.
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (version === 2) {
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R32F, width, height);
    } else {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.FLOAT, null);
    }
    return texture;
}

// Uploads float32 values into a buffer's texture: the full rows, then the last, partial one.
export function uploadValues(gl, version, { texture, width }, values) {
    const channels = CHANNELS[version];
    const format = version === 2 ? gl.RED : gl.RGBA;
    let data = values;
    if (channels > 1) {
        data = new Float32Array(values.length * channels);
        values.forEach((value, index) => {
            data[index * channels] = value;
        });
    }
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const rows = Math.floor(values.length / width);
    if (rows > 0) {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, rows, format, gl.FLOAT, data.subarray(0, rows * width * channels));
    }
    const rest = values.length - rows * width;
    if (rest > 0) {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, rows, rest, 1, format, gl.FLOAT, data.subarray(rows * width * channels, values.length * channels));
    }
}

// The first `count` values of pixels read back in `channels` channels each (the red ones).
export function valuesOf(pixels, channels, count) {
    if (channels === 1) {
        return pixels.slice(0, count);
    }
    const values = new Float32Array(count);
    for (let index = 0; index < count; index++) {
        values[index] = pixels[index * channels];
    }
    return values;
}
