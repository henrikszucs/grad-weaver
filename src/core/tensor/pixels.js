// Tensors from and to pixels (Tensor.fromPixels(), tensor.toPixels(); see
// docs/plans/done/2026-12-03-tensors-on-resources.md): what an image source or a target is, told
// apart by what it has; and the host's way, through a 2D canvas or an ImageData. A GPU resource's
// device converts on the GPU (its `pixels`, as webgl/device/pixels.js). A pixel's channels are
// its stored numbers: 0 to 255 for 8-bit formats, the values themselves for float formats.

import { sampleImage } from "./resize.js";

// The formats of the application's textures that pixels are read from and written to, in
// WebGPU's names: true for an 8-bit format, whose stored numbers are 0 to 255.
export const FORMATS = Object.freeze({
    "rgba8unorm": true, "rg8unorm": true, "r8unorm": true,
    "rgba16float": false, "rg16float": false, "r16float": false,
    "rgba32float": false, "rg32float": false, "r32float": false
});

function requireSize(width, height, what) {
    if (!Number.isInteger(width) || width < 1 || !Number.isInteger(height) || height < 1) {
        throw new TypeError(`${what} needs a width and a height of 1 or more, not ${width} by ${height}.`);
    }
}

// What a source of fromPixels() is: { kind, width, height, ... }, kind "texture" (the
// application's WebGL texture: { texture, format, normalized }), "gpuTexture" (a GPUTexture),
// "data" (RGBA bytes: { data }) or "image" (anything a canvas draws: { source }).
function imageOf(source) {
    if (source === null || typeof source !== "object") {
        throw new TypeError(`fromPixels() takes an image, a video, a canvas, an ImageBitmap, a VideoFrame, an ImageData, or a texture of the resource, not ${String(source)}.`);
    }
    if (source.texture !== undefined) {
        const { texture, width, height, format = "rgba8unorm" } = source;
        requireSize(width, height, "A WebGL texture");
        if (!Object.hasOwn(FORMATS, format)) {
            throw new TypeError(`A texture's format is one of ${Object.keys(FORMATS).join(", ")}, not ${JSON.stringify(format)}.`);
        }
        return { "kind": "texture", texture, width, height, format, "normalized": FORMATS[format] };
    }
    if (typeof source.createView === "function") {
        return { "kind": "gpuTexture", "texture": source, "width": source.width, "height": source.height, "format": source.format, "normalized": FORMATS[source.format] };
    }
    if (source.data !== undefined) {
        const { data, width, height } = source;
        requireSize(width, height, "An ImageData");
        if (!(data instanceof Uint8Array || data instanceof Uint8ClampedArray) || data.length !== width * height * 4) {
            throw new TypeError(`An ImageData of ${width} by ${height} holds ${width * height * 4} bytes, RGBA, in a Uint8ClampedArray or a Uint8Array.`);
        }
        return { "kind": "data", "data": new Uint8Array(data.buffer, data.byteOffset, data.length), width, height, "normalized": true };
    }
    const width = source.videoWidth ?? source.naturalWidth ?? source.displayWidth ?? source.width;
    const height = source.videoHeight ?? source.naturalHeight ?? source.displayHeight ?? source.height;
    if (width === 0 || height === 0) {
        throw new TypeError("The image has no pixels yet: a video before its first frame, or an image still loading.");
    }
    requireSize(width, height, "An image");
    return { "kind": "image", source, width, height, "normalized": true };
}

/** The sources of fromPixels() (one, or an array of one size) as images (imageOf()). */
export function imagesOf(sources) {
    const images = (Array.isArray(sources) ? sources : [sources]).map(imageOf);
    if (images.length === 0) {
        throw new RangeError("fromPixels() needs an image, or an array of them.");
    }
    const [{ width, height }] = images;
    const other = images.find((image) => image.width !== width || image.height !== height);
    if (other) {
        throw new RangeError(`The images of one tensor have one size, but one is ${width} by ${height} and another ${other.width} by ${other.height}.`);
    }
    return images;
}

// Throws unless `channels` is 1 to 4.
export function requireChannels(channels) {
    if (![1, 2, 3, 4].includes(channels)) {
        throw new TypeError(`"channels" is 1, 2, 3 or 4 (the first of R, G, B and A), not ${String(channels)}.`);
    }
}

// A canvas of `width` by `height` for the host's drawing: an OffscreenCanvas, or a page's canvas
// where there is none (WebKit on Windows).
function canvas(width, height) {
    if (typeof OffscreenCanvas === "function") {
        return new OffscreenCanvas(width, height);
    }
    if (typeof document !== "object") {
        throw new TypeError("Reading an image on the host needs a canvas, which this runtime lacks: pass an ImageData, or a GPU resource as \"resource\".");
    }
    const made = document.createElement("canvas");
    made.width = width;
    made.height = height;
    return made;
}

// The RGBA bytes of an image on the host.
async function rgbaOf(image) {
    if (image.kind === "data") {
        return image.data;
    }
    if (image.kind !== "image") {
        throw new TypeError("A texture is read on the resource that holds it: pass its id as \"resource\".");
    }
    const context = canvas(image.width, image.height).getContext("2d", { "willReadFrequently": true });
    context.drawImage(image.source, 0, 0);
    return context.getImageData(0, 0, image.width, image.height).data;
}

// The values of images on the host: [n, height, width, channels] of the size `resize` gives
// (resize.js), 0 to 255; `round` for an integer dtype.
export async function valuesOfImages(images, channels, resize, round) {
    const [{ width }] = images;
    const size = resize.width * resize.height * channels;
    const values = new Float64Array(images.length * size);
    for (const [k, image] of images.entries()) {
        const rgba = await rgbaOf(image);
        sampleImage((x, y, c) => rgba[(y * width + x) * 4 + c], width, image.height, resize, channels, values, k * size, round);
    }
    return values;
}

/**
 * What a target of toPixels() is: { kind, width, height, ... }, kind "texture" (the application's
 * WebGL texture), "gpuTexture", "data" (an ImageData, filled in place) or "canvas".
 */
export function targetOf(target) {
    if (target !== null && typeof target === "object" && typeof target.getContext === "function") {
        return { "kind": "canvas", "canvas": target, "width": target.width, "height": target.height, "normalized": true };
    }
    let image;
    try {
        image = imageOf(target);
    } catch {
        image = null;
    }
    if (image === null || image.kind === "image") {
        throw new TypeError("toPixels() draws into an ImageData, a canvas, or a texture of the tensor's resource.");
    }
    return image.kind === "data" ? { ...image, "data": target.data } : image;
}

// [height, width, channels] of a tensor that toPixels() draws: [h, w, c] or [1, h, w, c].
export function pixelShape(shape) {
    const dimensions = shape.length === 4 && shape[0] === 1 ? shape.slice(1) : shape;
    if (dimensions.length !== 3 || ![1, 2, 3, 4].includes(dimensions[2])) {
        throw new RangeError(`toPixels() draws a tensor of [height, width, channels] or [1, height, width, channels], channels 1 to 4, not [${shape.join(", ")}].`);
    }
    return dimensions;
}

// A value as an 8-bit target stores it: rounded, 0 to 255, NaN as 0.
const byteOf = (value) => (value >= 0 ? (value <= 255 ? Math.floor(value + 0.5) : 255) : 0);

/**
 * Draws values [height, width, channels] into a target on the host (targetOf(): "data" or a 2D
 * "canvas"): 1 channel as gray, 2 as gray and alpha, 3 as color, 4 as color and alpha.
 */
export function drawOnHost(values, [height, width, channels], target) {
    const rgba = target.kind === "data" ? target.data : new Uint8ClampedArray(width * height * 4);
    // Written a byte at a time: a megapixel a frame, and arrays made per pixel took 15 times as long.
    const color = channels >= 3;
    const alpha = channels === 2 || channels === 4;
    for (let p = 0, at = 0; p < width * height; p++, at += channels) {
        const first = byteOf(values[at]);
        rgba[p * 4] = first;
        rgba[p * 4 + 1] = color ? byteOf(values[at + 1]) : first;
        rgba[p * 4 + 2] = color ? byteOf(values[at + 2]) : first;
        rgba[p * 4 + 3] = alpha ? byteOf(values[at + channels - 1]) : 255;
    }
    if (target.kind === "canvas") {
        const context = target.canvas.getContext("2d");
        if (context === null) {
            throw new TypeError("This canvas has a WebGL or WebGPU context: draw into it a tensor on the resource of its WebGL context, or into its current GPUTexture one on its WebGPU device's.");
        }
        context.putImageData(new ImageData(rgba, width, height), 0, 0);
    }
}
