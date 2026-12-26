// GPU cases: tensors from and to pixels and buffers on WebGPU (Tensor.fromPixels(), toPixels(),
// fromBuffer(), toBuffer()), on a resource of the application's GPUDevice, whose textures and
// buffers the cases make. An ImageData and GPUTextures (8-bit, BGRA, one channel, float) become
// the tensor the host makes of the same pixels; in a browser, images, canvases, ImageBitmaps,
// VideoFrames too; a tensor draws into a GPUTexture as the host draws into an ImageData; values
// go from and to the application's GPUBuffers at offsets; and what does not go.

import gw from "../../../src/index.js";
import { findGPU } from "../../../src/backend/webgpu/adapters.js";
import { resizing, sampleImage } from "../../../src/core/tensor/resize.js";
import { caseList, check, closeEnough, rejects, same } from "./checks.js";

export const { cases, add } = caseList();

// GPUTextureUsage and GPUBufferUsage, which Node has no globals of.
const TEXTURE = { "COPY_SRC": 0x01, "COPY_DST": 0x02, "BINDING": 0x04, "RENDER": 0x10 };
const BUFFER = { "MAP_READ": 0x01, "COPY_SRC": 0x04, "COPY_DST": 0x08, "STORAGE": 0x80 };
const [WIDTH, HEIGHT] = [5, 3];

// The application's GPUDevice, with "shader-f16" where the adapter has it, and a resource on it.
async function onApplicationDevice(work) {
    const adapter = await (await findGPU()).requestAdapter();
    const device = await adapter.requestDevice({ "requiredFeatures": adapter.features.has("shader-f16") ? ["shader-f16"] : [] });
    const resource = await gw.backend.addResource({ "backend": "webgpu", device });
    try {
        return await work(device, resource);
    } finally {
        await gw.backend.removeResource(resource);
        device.destroy();
    }
}

// RGBA bytes of WIDTH by HEIGHT pixels, each of its own color, some not opaque.
function pictureBytes() {
    return Uint8Array.from({ "length": WIDTH * HEIGHT * 4 }, (_, k) => (k * 29 + 7) % 256);
}

// A texture of the application, with `data` (rows of `bytes` a pixel) written in.
function textureOf(device, format, width, height, data, bytes, usage = TEXTURE.BINDING | TEXTURE.COPY_DST) {
    const texture = device.createTexture({ "size": [width, height], format, usage });
    if (data !== null) {
        device.queue.writeTexture({ texture }, data, { "bytesPerRow": width * bytes, "rowsPerImage": height }, [width, height]);
    }
    return texture;
}

// The contents of a texture of `bytes` a pixel, rows from the top, as `Array` (a typed array's type).
async function readTexture(device, texture, width, height, bytes, Array = Uint8Array) {
    const row = Math.ceil((width * bytes) / 256) * 256;
    const staging = device.createBuffer({ "size": row * height, "usage": BUFFER.MAP_READ | BUFFER.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { "buffer": staging, "bytesPerRow": row }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(1);
    const all = new Uint8Array(staging.getMappedRange().slice(0));
    staging.destroy();
    const packed = new Uint8Array(width * bytes * height);
    for (let y = 0; y < height; y++) {
        packed.set(all.subarray(y * row, y * row + width * bytes), y * width * bytes);
    }
    return [...new Array(packed.buffer)];
}

// The values of a tensor made of `source` on `resource` and of `host` on the host.
async function bothWays(source, host, resource, options) {
    const tensors = [await gw.data.Tensor.fromPixels(source, { ...options, resource }), await gw.data.Tensor.fromPixels(host, options)];
    const [onGpu, onHost] = await Promise.all(tensors.map(async (tensor) => ({ "where": tensor.resource, "shape": tensor.shape, "values": Array.from(await tensor.data()) })));
    tensors.forEach((tensor) => tensor.dispose());
    return { onGpu, onHost };
}

add("an ImageData and GPUTextures become on the GPU the tensor the host makes of their pixels", async () => {
    await onApplicationDevice(async (device, resource) => {
        const bytes = pictureBytes();
        const data = { "data": bytes, "width": WIDTH, "height": HEIGHT };
        const rgba = textureOf(device, "rgba8unorm", WIDTH, HEIGHT, bytes, 4);
        const bgra = textureOf(device, "bgra8unorm", WIDTH, HEIGHT, Uint8Array.from(bytes, (_, k) => bytes[k - (k % 4) + [2, 1, 0, 3][k % 4]]), 4);
        const dtypes = ["float32", "uint8", "int32", "bool", ...(typeof Float16Array === "function" ? ["float16"] : [])];
        for (const [name, source] of Object.entries({ "an ImageData": data, "an rgba8unorm GPUTexture": rgba, "a bgra8unorm GPUTexture": bgra })) {
            for (const [k, dtype] of dtypes.entries()) {
                const channels = [3, 1, 4, 2, 3][k];
                const { onGpu, onHost } = await bothWays(source, data, resource, { channels, dtype });
                check(onGpu.where === resource && onHost.where === "host", `${name}: where the tensors are`);
                same(onGpu.shape, [HEIGHT, WIDTH, channels], `${name}: shape`);
                same(onGpu.values, onHost.values, `${name}, ${channels} channels, ${dtype}`);
            }
        }
        const { onGpu, onHost } = await bothWays([data, rgba, bgra], [data, data, data], resource, { "channels": 4 });
        same(onGpu.shape, [3, HEIGHT, WIDTH, 4], "three images: shape");
        same(onGpu.values, onHost.values, "three images");
        const red = textureOf(device, "r8unorm", 2, 1, new Uint8Array([9, 200]), 1);
        const floats = new Float32Array([-1.5, 1000.25, 0.125, 3, 2 ** -20, -7, 65504.5, 0.1]);
        const wide = textureOf(device, "rgba32float", 2, 1, floats, 16);
        const tensors = [await gw.data.Tensor.fromPixels(red, { resource, "channels": 4 }), await gw.data.Tensor.fromPixels(wide, { resource, "channels": 4 })];
        same(Array.from(await tensors[0].data()), [9, 0, 0, 255, 200, 0, 0, 255], "r8unorm: red, none, opaque");
        same(Array.from(await tensors[1].data()), Array.from(floats), "rgba32float: its values");
        tensors.forEach((tensor) => tensor.dispose());
        const unbound = textureOf(device, "rgba8unorm", 1, 1, null, 4, TEXTURE.COPY_DST);
        await rejects(gw.data.Tensor.fromPixels(unbound, { resource }), (error) => error instanceof TypeError && /TEXTURE_BINDING/.test(error.message), "a texture without TEXTURE_BINDING");
        await rejects(gw.data.Tensor.fromPixels(rgba), (error) => error instanceof TypeError && /read on the resource that holds it/.test(error.message), "a GPUTexture on the host");
    });
});

add("an image is resized on the GPU as on the host: fill, cover and contain, larger and smaller, bilinear, nearest and area, 8-bit and float", async () => {
    await onApplicationDevice(async (device, resource) => {
        const bytes = pictureBytes();
        const data = { "data": bytes, "width": WIDTH, "height": HEIGHT };
        const rgba = textureOf(device, "rgba8unorm", WIDTH, HEIGHT, bytes, 4);
        for (const interpolation of ["bilinear", "nearest", "area"]) {
            for (const fit of ["fill", "cover", "contain"]) {
                // [2, 3] with "cover" puts centres on edges: nearest takes the later pixel.
                for (const size of [[7, 11], [2, 3], [HEIGHT, WIDTH], [4, 4]]) {
                    for (const [label, source] of [["an ImageData", data], ["a texture", rgba]]) {
                        for (const dtype of ["float32", "uint8"]) {
                            const what = `${label}, ${interpolation}, ${fit} to [${size}], ${dtype}`;
                            const { onGpu, onHost } = await bothWays(source, data, resource, { "channels": 4, size, fit, interpolation, dtype });
                            same(onGpu.shape, [...size, 4], `${what}: shape`);
                            if (interpolation === "nearest") {
                                same(onGpu.values, onHost.values, what);
                            } else {
                                closeEnough(onGpu.values, onHost.values, dtype, what);
                            }
                        }
                    }
                }
            }
        }
        // Area shrinking by 8: 64 or more pixels a value.
        const large = { "data": Uint8Array.from({ "length": 40 * 24 * 4 }, (_, k) => (k * 53 + (k >> 6)) % 256), "width": 40, "height": 24 };
        for (const fit of ["fill", "cover", "contain"]) {
            const { onGpu, onHost } = await bothWays(large, large, resource, { "channels": 3, "size": [3, 5], fit, "interpolation": "area" });
            closeEnough(onGpu.values, onHost.values, "float32", `40 by 24 made 5 by 3, area, ${fit}`);
        }
        // Widths at which float32 rounds a centre on an edge to the earlier pixel, with or
        // without a fused multiply-add: whole numbers take the later one, as the host does.
        const strip = { "data": Uint8Array.from({ "length": 14 * 2 * 4 }, (_, k) => (k * 37) % 256), "width": 14, "height": 2 };
        for (const width of [11, 23, 31]) {
            const { onGpu, onHost } = await bothWays(strip, strip, resource, { "channels": 4, "size": [2, width], "interpolation": "nearest" });
            same(onGpu.values, onHost.values, `14 pixels to ${width}, nearest`);
        }
        const floats = new Float32Array([-1.5, 1000.25, 0.125, 3, 2 ** -20, -7, 65504.5, 0.1]);
        const wide = textureOf(device, "rgba32float", 2, 1, floats, 16);
        for (const interpolation of ["bilinear", "nearest", "area"]) {
            const expected = new Float64Array(3 * 5 * 4);
            sampleImage((x, y, c) => floats[x * 4 + c], 2, 1, resizing(2, 1, [3, 5], "fill", interpolation), 4, expected, 0, false);
            const tensor = await gw.data.Tensor.fromPixels(wide, { resource, "channels": 4, "size": [3, 5], interpolation });
            closeEnough(Array.from(await tensor.data()), Array.from(expected), "float32", `rgba32float, made 5 by 3, ${interpolation}`);
            tensor.dispose();
        }
    });
});

if (typeof createImageBitmap === "function") {
    add("an image, a canvas, an ImageBitmap and a VideoFrame become on the GPU the tensor the host makes of them", async () => {
        await onApplicationDevice(async (device, resource) => {
            const bytes = pictureBytes().map((value, k) => (k % 4 === 3 ? 255 : value));
            const image = new ImageData(Uint8ClampedArray.from(bytes), WIDTH, HEIGHT);
            const canvas = typeof document === "object" ? document.createElement("canvas") : new OffscreenCanvas(WIDTH, HEIGHT);
            [canvas.width, canvas.height] = [WIDTH, HEIGHT];
            canvas.getContext("2d").putImageData(image, 0, 0);
            const sources = { "an ImageData": image, "a canvas": canvas, "an ImageBitmap": await createImageBitmap(image) };
            if (typeof VideoFrame === "function") {
                sources["a VideoFrame"] = new VideoFrame(canvas, { "timestamp": 0 });
            }
            for (const [name, source] of Object.entries(sources)) {
                const { onGpu, onHost } = await bothWays(source, source, resource, { "channels": 3 });
                same(onGpu.values, onHost.values, name);
            }
            sources["a VideoFrame"]?.close();
        });
    });

    // Chromium on SwiftShader fails to copy a VideoFrame with an OperationError, where Firefox
    // refuses one with a TypeError: either way the picture goes through an ImageBitmap. Here the
    // queue fails every copy of anything but an ImageBitmap so.
    add("a picture the queue fails to copy (an OperationError, as Chromium's on SwiftShader) goes through an ImageBitmap", async () => {
        const real = await (await (await findGPU()).requestAdapter()).requestDevice();
        const forward = (target, key) => {
            const value = Reflect.get(target, key, target);
            return typeof value === "function" ? value.bind(target) : value;
        };
        let failed = 0;
        const queue = new Proxy(real.queue, {
            get(target, key) {
                return key !== "copyExternalImageToTexture" ? forward(target, key) : (source, ...rest) => {
                    if (source.source?.constructor?.name !== "ImageBitmap") {
                        failed += 1;
                        throw Object.assign(new Error("Failed to copy content from video element."), { "name": "OperationError" });
                    }
                    return target.copyExternalImageToTexture(source, ...rest);
                };
            }
        });
        const device = new Proxy(real, { "get": (target, key) => (key === "queue" ? queue : forward(target, key)) });
        const resource = await gw.backend.addResource({ "backend": "webgpu", device });
        try {
            const image = new ImageData(Uint8ClampedArray.from(pictureBytes().map((value, k) => (k % 4 === 3 ? 255 : value))), WIDTH, HEIGHT);
            const canvas = typeof document === "object" ? document.createElement("canvas") : new OffscreenCanvas(WIDTH, HEIGHT);
            [canvas.width, canvas.height] = [WIDTH, HEIGHT];
            canvas.getContext("2d").putImageData(image, 0, 0);
            const { onGpu, onHost } = await bothWays(canvas, canvas, resource, { "channels": 3 });
            same(onGpu.values, onHost.values, "the canvas, through an ImageBitmap");
            check(failed === 1, `the queue failed the copy once, not ${failed} times`);
        } finally {
            await gw.backend.removeResource(resource);
            real.destroy();
        }
    });

    // Chromium's SwiftShader on Linux (headless, Chromium 160) destroys the devices of its GPU process
    // where a canvas's current texture is written, a render pass's clear as well, which would lose
    // those of the cases after this one too.
    add("a tensor on the GPU draws into a canvas's current texture as the host draws into an ImageData", async () => {
        const adapter = await (await findGPU()).requestAdapter();
        if (adapter.info?.architecture === "swiftshader" && /Linux/.test(navigator.userAgent)) {
            return { "skipped": "Chromium's SwiftShader on Linux loses its devices where a canvas's current texture is written" };
        }
        return onApplicationDevice(async (device, resource) => {
            const canvas = typeof document === "object" ? document.createElement("canvas") : new OffscreenCanvas(WIDTH, HEIGHT);
            [canvas.width, canvas.height] = [WIDTH, HEIGHT];
            const context = canvas.getContext("webgpu");
            const format = navigator.gpu.getPreferredCanvasFormat();
            context.configure({ device, format, "usage": TEXTURE.RENDER | TEXTURE.COPY_SRC, "alphaMode": "premultiplied" });
            const host = new gw.data.Tensor(Array.from({ "length": WIDTH * HEIGHT * 3 }, (_, k) => (k * 13) % 256), [HEIGHT, WIDTH, 3]);
            const onGpu = await host.to(resource);
            const expected = { "data": new Uint8ClampedArray(WIDTH * HEIGHT * 4), "width": WIDTH, "height": HEIGHT };
            await host.toPixels(expected);
            const texture = context.getCurrentTexture();
            await onGpu.toPixels(texture);
            const read = await readTexture(device, texture, WIDTH, HEIGHT, 4);
            const order = format === "bgra8unorm" ? [2, 1, 0, 3] : [0, 1, 2, 3];
            same(read.map((_, k) => read[k - (k % 4) + order[k % 4]]), Array.from(expected.data), `the canvas's ${format} texture`);
            await rejects(onGpu.toPixels(canvas), (error) => error instanceof TypeError && /current GPUTexture/.test(error.message), "the canvas itself");
            [host, onGpu].forEach((tensor) => tensor.dispose());
        });
    });
}

// "contain" with bilinear and area told what is outside the image from the centre in floats: on
// the image's edge, f32 on the GPU and float64 on the host rounded to different sides, one giving
// 0 and the other the edge's pixel. Now each compares the pixel's column and row.
add("contain leaves the same pixels 0 on the GPU and the host where a centre is on the image's edge", async () => {
    await onApplicationDevice(async (device, resource) => {
        // 28 by 28, no pixel near 0: made 9 wide in the middle of 12, 14, 20, 24 and 28, a centre
        // is on each edge (and on the top and bottom edges, the other way round).
        const data = Uint8Array.from({ "length": 28 * 28 * 4 }, (_, k) => 100 + ((k * 31 + (k >> 7)) % 156));
        const image = { data, "width": 28, "height": 28 };
        const texture = textureOf(device, "rgba8unorm", 28, 28, data, 4);
        for (const interpolation of ["bilinear", "nearest", "area"]) {
            for (const size of [[9, 12], [9, 14], [9, 20], [9, 24], [9, 28], [12, 9], [20, 9]]) {
                for (const [label, source] of [["an ImageData", image], ["a texture", texture]]) {
                    const what = `${label}, ${interpolation}, 28 by 28 in [${size}]`;
                    const options = { "channels": 4, size, "fit": "contain", interpolation };
                    const [onGpu, onHost] = [await gw.data.Tensor.fromPixels(source, { ...options, resource }), await gw.data.Tensor.fromPixels(image, options)];
                    const [gpuValues, hostValues] = [Array.from(await onGpu.data()), Array.from(await onHost.data())];
                    same(gpuValues.map((value) => value === 0), hostValues.map((value) => value === 0), `${what}: the pixels outside`);
                    if (interpolation === "nearest") {
                        same(gpuValues, hostValues, what);
                    } else {
                        closeEnough(gpuValues, hostValues, "float32", what);
                    }
                    [onGpu, onHost].forEach((tensor) => tensor.dispose());
                }
            }
        }
        texture.destroy();
    });
});

add("a tensor on the GPU draws into a GPUTexture as the host draws into an ImageData", async () => {
    await onApplicationDevice(async (device, resource) => {
        const usage = TEXTURE.RENDER | TEXTURE.COPY_SRC;
        for (const channels of [1, 2, 3, 4]) {
            const values = Array.from({ "length": WIDTH * HEIGHT * channels }, (_, k) => [k * 20.4, -5, 300, NaN, 127.5][k % 5]);
            const host = new gw.data.Tensor(values, [1, HEIGHT, WIDTH, channels]);
            const onGpu = await host.to(resource);
            const expected = { "data": new Uint8ClampedArray(WIDTH * HEIGHT * 4), "width": WIDTH, "height": HEIGHT };
            await host.toPixels(expected);
            const rgba = textureOf(device, "rgba8unorm", WIDTH, HEIGHT, null, 4, usage);
            await onGpu.toPixels(rgba);
            same(await readTexture(device, rgba, WIDTH, HEIGHT, 4), Array.from(expected.data), `${channels} channels into rgba8unorm`);
            const bgra = textureOf(device, "bgra8unorm", WIDTH, HEIGHT, null, 4, usage);
            await onGpu.toPixels(bgra);
            const swapped = await readTexture(device, bgra, WIDTH, HEIGHT, 4);
            same(swapped.map((_, k) => swapped[k - (k % 4) + [2, 1, 0, 3][k % 4]]), Array.from(expected.data), `${channels} channels into bgra8unorm`);
            [host, onGpu].forEach((tensor) => tensor.dispose());
        }
        const values = [-1.5, 1000.25, 0.125, 3, 2, -7, 65504.5, 0.1];
        const onGpu = await new gw.data.Tensor(values, [1, 2, 4]).to(resource);
        const wide = textureOf(device, "rgba32float", 2, 1, null, 16, usage);
        await onGpu.toPixels(wide);
        same(await readTexture(device, wide, 2, 1, 16, Float32Array), values.map(Math.fround), "rgba32float: the values");
        const unrendered = textureOf(device, "rgba8unorm", 2, 1, null, 4, TEXTURE.BINDING);
        await rejects(onGpu.toPixels(unrendered), (error) => error instanceof TypeError && /RENDER_ATTACHMENT/.test(error.message), "a texture without RENDER_ATTACHMENT");
        const host = new gw.data.Tensor(values, [1, 2, 4]);
        await rejects(host.toPixels(wide), (error) => error instanceof TypeError && /move the tensor there/.test(error.message), "a tensor on the host into a GPUTexture");
        [onGpu, host].forEach((tensor) => tensor.dispose());
    });
});

add("tensors of one width and several heights draw with one render pipeline", async () => {
    await onApplicationDevice(async (device, resource) => {
        // The shader of a draw reads the tensor by its width alone: a height makes no other one.
        let pipelines = 0;
        const createRenderPipeline = device.createRenderPipeline.bind(device);
        device.createRenderPipeline = (descriptor) => {
            pipelines += 1;
            return createRenderPipeline(descriptor);
        };
        for (const height of [1, 2, 3, 4]) {
            const values = Array.from({ "length": height * WIDTH * 4 }, (_, k) => (k * 37) % 256);
            const onGpu = await new gw.data.Tensor(values, [height, WIDTH, 4]).to(resource);
            const texture = textureOf(device, "rgba8unorm", WIDTH, height, null, 4, TEXTURE.RENDER | TEXTURE.COPY_SRC);
            await onGpu.toPixels(texture);
            same(await readTexture(device, texture, WIDTH, height, 4), values, `${height} rows`);
            texture.destroy();
            onGpu.dispose();
        }
        same(pipelines, 1, "render pipelines made");
    });
});

add("a tensor copies from and to the application's GPUBuffer, at offsets, in the dtypes it holds as they are", async () => {
    await onApplicationDevice(async (device, resource) => {
        const buffer = device.createBuffer({ "size": 64, "usage": BUFFER.STORAGE | BUFFER.COPY_SRC | BUFFER.COPY_DST });
        const read = async (size) => {
            const staging = device.createBuffer({ size, "usage": BUFFER.MAP_READ | BUFFER.COPY_DST });
            const encoder = device.createCommandEncoder();
            encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
            device.queue.submit([encoder.finish()]);
            await staging.mapAsync(1);
            const bytes = new Uint8Array(staging.getMappedRange().slice(0));
            staging.destroy();
            return bytes;
        };
        for (const [dtype, values] of [["float32", [1.5, -0, NaN, 3.25, -7, 1e30]], ["int32", [-5, 7, 2 ** 31 - 1, 0, -(2 ** 31), 9]], ["uint32", [1, 2 ** 32 - 1, 0, 4, 5, 6]], ["bool", [1, 0, 0, 1, 1, 0]]]) {
            const host = new gw.data.Tensor(values, [2, 3], { dtype });
            const bytes = await host.bytes();
            const words = dtype === "bool" ? new Uint8Array(new Uint32Array(Array.from(bytes)).buffer) : bytes;
            device.queue.writeBuffer(buffer, 8, words);
            const tensor = await gw.data.Tensor.fromBuffer(buffer, [2, 3], { resource, dtype, "offset": 8 });
            check(tensor.resource === resource && tensor.dtype === dtype, `${dtype}: where the tensor is`);
            same(Array.from(await tensor.data()), Array.from(await host.data()), `${dtype}: from offset 8`);
            await tensor.toBuffer(buffer, { "offset": 40 });
            same(Array.from((await read(64)).subarray(40, 64)), Array.from(words), `${dtype}: into offset 40`);
            [host, tensor].forEach((each) => each.dispose());
        }
        await rejects(gw.data.Tensor.fromBuffer(buffer, [2], { resource, "dtype": "int8" }), (error) => error instanceof TypeError && /as they are/.test(error.message), "int8");
        await rejects(gw.data.Tensor.fromBuffer(buffer, [2], { resource, "offset": 6 }), (error) => error instanceof RangeError, "an offset not a multiple of 4");
        await rejects(gw.data.Tensor.fromBuffer(buffer, [20], { resource }), (error) => error instanceof RangeError, "more than the buffer holds");
        await rejects(gw.data.Tensor.fromBuffer(buffer, [2]), (error) => error instanceof TypeError && /"resource" option/.test(error.message), "no resource");
        const unreadable = device.createBuffer({ "size": 16, "usage": BUFFER.COPY_DST });
        await rejects(gw.data.Tensor.fromBuffer(unreadable, [2], { resource }), (error) => error instanceof TypeError && /COPY_SRC/.test(error.message), "a buffer without COPY_SRC");
        const host = new gw.data.Tensor([1, 2], [2]);
        await rejects(host.toBuffer(buffer), (error) => error instanceof TypeError && /move the tensor there/.test(error.message), "a tensor on the host");
        host.dispose();
    });
});
