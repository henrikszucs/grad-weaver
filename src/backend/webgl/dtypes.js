// How the WebGL backends hold each dtype, by the device's kind of texels (device/textures.js):
// layoutOf() gives the GLSL type a dtype is calculated in, and how host values become what the
// texels hold and back. float32 only, so far: the other dtypes run on the host.

import { getDType } from "../../core/dtype/index.js";

/**
 * The layout of a dtype on a device whose texels are `texels`, or null if only the host can hold
 * it: { compute }, the GLSL type it is calculated in ("float", "int" or "uint").
 */
export function layoutOf(dtype, texels) {
    if (getDType(dtype).name !== "float32") {
        return null;
    }
    return texels === "words" || texels === "floats" ? FLOAT32 : null;
}

const FLOAT32 = Object.freeze({ "compute": "float" });

/**
 * Host values of a dtype (its typed array) as the texels of a kind hold them: words (a
 * Uint32Array) or float32 values (a Float32Array).
 */
export function toTexels(values, dtype, texels) {
    const floats = values instanceof Float32Array ? values : Float32Array.from(values);
    return texels === "words" ? new Uint32Array(floats.buffer, floats.byteOffset, floats.length) : floats;
}

// Values read back from texels of a kind (words or float32 values), in the dtype's typed array.
export function fromTexels(values, dtype, texels) {
    return texels === "words" ? new Float32Array(values.buffer, values.byteOffset, values.length) : values;
}
