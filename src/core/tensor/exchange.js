// What a tensor exchanges with images, textures and the application's GPU buffers
// (Tensor.fromPixels() and toPixels(), fromBuffer() and toBuffer(); see
// docs/plans/done/2026-12-03-tensors-on-resources.md): on the host (pixels.js), or on the device of
// its resource, which converts on the GPU (its `pixels`), each in a turn of the device. `make`
// is how the Tensor class makes a tensor: { host(values, shape, dtype), onResource(place, shape,
// dtype) }, so that this module does not import it.

import { getDType } from "../dtype/index.js";
import { sizeOf, validateShape } from "../graph/shape.js";
import { requireOptions } from "../options.js";
import { inTurn } from "../runtime/turns.js";
import { deviceOf, drawOnDevice, requireStorable, withBuffer } from "./device.js";
import { drawOnHost, imagesOf, pixelShape, requireChannels, targetOf, valuesOfImages } from "./pixels.js";
import { resizing } from "./resize.js";

// The dtypes a GPU buffer holds as they are, 4 bytes a value (bool as 0 or 1).
const RAW = new Set(["float32", "int32", "uint32", "bool"]);

// A tensor of the pixels of images (Tensor.fromPixels()), resized to `size` as `fit` and
// `interpolation` ask (resize.js); an integer dtype takes the nearest integer of a value.
export async function fromPixels(source, options = {}, make) {
    const { resource = "host", channels = 3, dtype = "float32", size, fit, interpolation } = requireOptions(options, ["resource", "channels", "dtype", "size", "fit", "interpolation"], "The options of Tensor.fromPixels()");
    requireChannels(channels);
    const name = getDType(dtype).name;
    const round = getDType(name).kind === "int";
    const images = imagesOf(source);
    const resize = resizing(images[0].width, images[0].height, size, fit, interpolation);
    const shape = [...(Array.isArray(source) ? [images.length] : []), resize.height, resize.width, channels];
    const device = deviceOf(resource);
    if (device === null) {
        return make.host(await valuesOfImages(images, channels, resize, round), shape, name);
    }
    requireStorable(device, resource, name);
    if (device.pixels === undefined) {
        // A device that reads no images itself ("vulkan") is given the values read on the host.
        const read = make.host(await valuesOfImages(images, channels, resize, round), shape, name);
        try {
            return await read.to(resource);
        } finally {
            read.dispose();
        }
    }
    const buffer = await withBuffer(device, name, sizeOf(shape), (target) => device.pixels.read(images, { channels, "dtype": name, resize, round }, target));
    return make.onResource({ resource, device, buffer }, shape, name);
}

// Draws a tensor ({ place, shape, dtype, data() }) into a target (tensor.toPixels()).
export async function toPixels({ place, shape, dtype, data }, target) {
    const [height, width, channels] = pixelShape(shape);
    const where = targetOf(target);
    if (where.width !== width || where.height !== height) {
        throw new RangeError(`The target is ${where.width} by ${where.height} pixels, the tensor ${width} by ${height}.`);
    }
    if (place?.device.pixels?.draws(where)) {
        await drawOnDevice(place, { "count": sizeOf(shape), dtype, width, height, channels }, where);
    } else if (where.kind === "texture" || where.kind === "gpuTexture") {
        throw new TypeError("A texture is drawn into from a tensor on the resource that holds it: move the tensor there with to().");
    } else {
        drawOnHost(await data(), [height, width, channels], where);
    }
}

// Throws unless a GPU buffer holds the values of `dtype` as they are.
function requireRaw(dtype) {
    if (!RAW.has(dtype)) {
        throw new TypeError(`A GPU buffer holds float32, int32, uint32 or bool (0 or 1) values as they are, 4 bytes each, not ${dtype}.`);
    }
}

// A tensor of the values in the application's buffer (Tensor.fromBuffer()): a GPUBuffer of a
// "webgpu" resource's device, or a WebGLBuffer of a "webgl2" resource's context, copied there
// (the device's `bufferCopies`).
export async function fromBuffer(buffer, shape, options = {}, make) {
    const { resource, dtype = "float32", offset = 0 } = requireOptions(options, ["resource", "dtype", "offset"], "The options of Tensor.fromBuffer()");
    const name = getDType(dtype).name;
    const dimensions = validateShape(shape);
    const device = typeof resource === "string" ? deviceOf(resource) : null;
    const copies = device?.bufferCopies ?? null;
    if (copies === null) {
        throw new TypeError("fromBuffer() copies a GPUBuffer on the \"webgpu\" resource of its device, or a WebGLBuffer on the \"webgl2\" resource of its context, whose id is its \"resource\" option.");
    }
    requireRaw(name);
    const count = sizeOf(dimensions);
    copies.require(buffer, count * 4, offset, false);
    const target = await withBuffer(device, name, count, (into) => copies.from(buffer, into, count, offset));
    return make.onResource({ resource, device, "buffer": target }, [...dimensions], name);
}

// Copies a tensor ({ place, shape, dtype }) on a "webgpu" or "webgl2" resource into the
// application's buffer of its device or context (tensor.toBuffer()).
export async function toBuffer({ place, shape, dtype }, buffer, options = {}) {
    const { offset = 0 } = requireOptions(options, ["offset"], "The options of toBuffer()");
    const device = place?.device;
    const copies = device?.bufferCopies ?? null;
    if (copies === null) {
        throw new TypeError("toBuffer() copies a tensor on a \"webgpu\" or \"webgl2\" resource into a buffer of its device or context: move the tensor there with to().");
    }
    requireRaw(dtype);
    const count = sizeOf(shape);
    copies.require(buffer, count * 4, offset, true);
    if (count > 0) {
        await inTurn(device, async () => {
            copies.to(place.buffer, buffer, count, offset);
            await device.submit();
        });
    }
}
