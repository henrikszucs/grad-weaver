// What a tensor exchanges with images, textures and the application's GPU buffers
// (Tensor.fromPixels() and toPixels(), fromBuffer() and toBuffer(); see
// docs/plans/done/2026-12-03-tensors-on-resources.md): on the host (pixels.js), or on the device of
// its resource, which converts on the GPU (its `pixels`), each in a turn of the device. `make`
// is how the Tensor class makes a tensor: { host(values, shape, dtype), onResource(place, shape,
// dtype) }, so that this module does not import it.

import { getDType } from "../dtype/index.js";
import { sizeOf, validateShape } from "../graph/shape.js";
import { inTurn } from "../runtime/turns.js";
import { deviceOf, drawOnDevice, requireStorable, withBuffer } from "./device.js";
import { drawOnHost, imagesOf, pixelShape, requireChannels, targetOf, valuesOfImages } from "./pixels.js";
import { resizing } from "./resize.js";

// The dtypes a GPUBuffer holds as they are, 4 bytes a value (bool as 0 or 1).
const RAW = new Set(["float32", "int32", "uint32", "bool"]);
// GPUBufferUsage's COPY_SRC and COPY_DST.
const [COPY_SRC, COPY_DST] = [0x04, 0x08];

// A tensor of the pixels of images (Tensor.fromPixels()), resized to `size` as `fit` and
// `interpolation` ask (resize.js); an integer dtype takes the nearest integer of a value.
export async function fromPixels(source, { resource = "host", channels = 3, dtype = "float32", size, fit, interpolation } = {}, make) {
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

// Throws unless a GPUBuffer holds the values of `dtype` as they are.
function requireRaw(dtype) {
    if (!RAW.has(dtype)) {
        throw new TypeError(`A GPUBuffer holds float32, int32, uint32 or bool (0 or 1) values as they are, 4 bytes each, not ${dtype}.`);
    }
}

// A tensor on a "webgpu" resource of the values in the application's GPUBuffer of its device
// (Tensor.fromBuffer()), copied on the device.
export async function fromBuffer(buffer, shape, { resource, dtype = "float32", offset = 0 } = {}, make) {
    const name = getDType(dtype).name;
    const dimensions = validateShape(shape);
    const device = typeof resource === "string" ? deviceOf(resource) : null;
    if (typeof device?.pixels?.requireBuffer !== "function") {
        throw new TypeError("fromBuffer() copies a GPUBuffer on the \"webgpu\" resource of its device, whose id is its \"resource\" option.");
    }
    requireRaw(name);
    const count = sizeOf(dimensions);
    device.pixels.requireBuffer(buffer, COPY_SRC, count * 4, offset);
    const target = await withBuffer(device, name, count, (into) => device.copy(buffer, into, count * 4, offset, 0));
    return make.onResource({ resource, device, "buffer": target }, [...dimensions], name);
}

// Copies a tensor ({ place, shape, dtype }) on a "webgpu" resource into the application's
// GPUBuffer of its device (tensor.toBuffer()).
export async function toBuffer({ place, shape, dtype }, buffer, { offset = 0 } = {}) {
    const device = place?.device;
    if (typeof device?.pixels?.requireBuffer !== "function") {
        throw new TypeError("toBuffer() copies a tensor on a \"webgpu\" resource into a GPUBuffer of its device: move the tensor there with to().");
    }
    requireRaw(dtype);
    const count = sizeOf(shape);
    device.pixels.requireBuffer(buffer, COPY_DST, count * 4, offset);
    if (count > 0) {
        await inTurn(device, async () => {
            device.copy(place.buffer, buffer, count * 4, 0, offset);
            await device.submit();
        });
    }
}
