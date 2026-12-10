// WebGL cases: tensors from and to pixels on the GPU (Tensor.fromPixels(), tensor.toPixels()).
// An ImageData, a canvas, an ImageBitmap, a VideoFrame and a video become the tensor the host
// makes of them; the application's texture too, in an 8-bit and a float format, its parameters
// left as they were; a tensor draws into the application's texture and into the canvas as the
// host draws into an ImageData; and what does not go.

import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { resizing, sampleImage } from "../../../src/core/tensor/resize.js";
import { caseList, check, closeEnough, rejects, same } from "../webgpu/checks.js";

export const { cases, add } = caseList();

const NAMES = { "webgl2": "webgl2", "webgl": "webgl" };
const [WIDTH, HEIGHT] = [7, 5];

// An ImageData of WIDTH by HEIGHT opaque pixels, each of its own color.
function picture() {
    const data = new Uint8ClampedArray(WIDTH * HEIGHT * 4);
    for (let p = 0; p < WIDTH * HEIGHT; p++) {
        data.set([(p * 37) % 256, (p * 11 + 50) % 256, 255 - p * 3, 255], p * 4);
    }
    return new ImageData(data, WIDTH, HEIGHT);
}

// A canvas of `width` by `height`: a page's where there is one (a video can capture it), else an
// OffscreenCanvas.
function newCanvas(width, height) {
    const canvas = typeof document === "object" ? document.createElement("canvas") : new OffscreenCanvas(width, height);
    canvas.width = width;
    canvas.height = height;
    return canvas;
}

// A canvas of the picture.
function canvasOf(image) {
    const canvas = newCanvas(image.width, image.height);
    canvas.getContext("2d").putImageData(image, 0, 0);
    return canvas;
}

// A video of the canvas (captureStream()), once it shows a frame; null where none comes. play() is
// not awaited: in WebKit without a media pipeline (WPE on WSL) it never settles.
async function videoOf(canvas) {
    if (typeof canvas.captureStream !== "function" || typeof document !== "object") {
        return null;
    }
    const video = document.createElement("video");
    video.muted = true;
    video.srcObject = canvas.captureStream();
    video.play().catch(() => {});
    const started = performance.now();
    while (video.videoWidth === 0 && performance.now() - started < 3000) {
        await new Promise((resolve) => setTimeout(resolve, 20));
    }
    return video.videoWidth === canvas.width ? video : null;
}

// A WebGL context of the backend's version on a canvas of its own, with a resource in it.
async function sharedContext({ backend, options }, size = [1, 1]) {
    const canvas = newCanvas(...size);
    const gl = canvas.getContext(NAMES[backend], { "preserveDrawingBuffer": true });
    const resource = await gw.backend.addResource({ backend, "device": gl, options });
    return { gl, canvas, resource };
}

// A texture of the application, of `width` by `height`, its pixels `pixels` (RGBA bytes, or
// floats with `float`), with linear filtering and repeated edges.
function appTexture(gl, width, height, pixels, float = false) {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    if (typeof gl.createVertexArray === "function") {
        gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    }
    const format = float && typeof gl.createVertexArray === "function" ? gl.RGBA32F : gl.RGBA;
    gl.texImage2D(gl.TEXTURE_2D, 0, format, width, height, 0, gl.RGBA, float ? gl.FLOAT : gl.UNSIGNED_BYTE, pixels);
    return texture;
}

// The pixels of a texture of the application, or of the canvas (`texture` null), as it reads
// them: RGBA bytes, or floats; rows from the bottom.
function readPixels(gl, texture, width, height, float = false) {
    if (typeof gl.createVertexArray === "function") {
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }
    const framebuffer = texture === null ? null : gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    if (texture !== null) {
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    }
    const pixels = float ? new Float32Array(width * height * 4) : new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, float ? gl.FLOAT : gl.UNSIGNED_BYTE, pixels);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(framebuffer);
    return Array.from(pixels);
}

// The values of a tensor made of `source` on `resource` and on the host, read back.
async function bothWays(source, resource, options) {
    const tensors = [await gw.data.Tensor.fromPixels(source, { ...options, resource }), await gw.data.Tensor.fromPixels(source, options)];
    const [onGpu, onHost] = await Promise.all(tensors.map(async (tensor) => ({ "where": tensor.resource, "shape": tensor.shape, "values": Array.from(await tensor.data()) })));
    tensors.forEach((tensor) => tensor.dispose());
    return { onGpu, onHost };
}

add("an ImageData, a canvas, an ImageBitmap, a VideoFrame and a video become on the GPU the tensor the host makes of them", async ({ backend, options }) => {
    const resource = await gw.backend.addResource({ backend, options });
    try {
        const image = picture();
        const canvas = canvasOf(image);
        const sources = { "an ImageData": image, "a canvas": canvas, "an ImageBitmap": await createImageBitmap(image) };
        if (typeof VideoFrame === "function") {
            sources["a VideoFrame"] = new VideoFrame(canvas, { "timestamp": 0 });
        }
        const video = await videoOf(canvas);
        if (video !== null) {
            sources["a video"] = video;
        }
        for (const [name, source] of Object.entries(sources)) {
            for (const [channels, dtype] of [[3, "float32"], [1, "uint8"], [4, "float32"], [2, "int16"]]) {
                const { onGpu, onHost } = await bothWays(source, resource, { channels, dtype });
                check(onGpu.where === resource && onHost.where === "host", `${name}: where the tensors are`);
                same(onGpu.shape, [HEIGHT, WIDTH, channels], `${name}: shape`);
                same(onGpu.values, onHost.values, `${name}, ${channels} channels, ${dtype}`);
            }
        }
        const { onGpu, onHost } = await bothWays([image, canvas, image], resource, { "channels": 3 });
        same(onGpu.shape, [3, HEIGHT, WIDTH, 3], "three images: shape");
        same(onGpu.values, onHost.values, "three images");
        same(onHost.values.slice(0, 6), [0, 50, 255, 37, 61, 252], "the host's: the stored numbers, from the top left");
        sources["a VideoFrame"]?.close();
        video?.pause();
    } finally {
        await gw.backend.removeResource(resource);
    }
});

add("an image is resized on the GPU as on the host: fill, cover and contain, larger and smaller, bilinear, nearest and area, 8-bit and float", async (configuration) => {
    const { gl, resource } = await sharedContext(configuration);
    try {
        const image = picture();
        const sources = { "an ImageData": image, "a canvas": canvasOf(image), "a texture": { "texture": appTexture(gl, WIDTH, HEIGHT, new Uint8Array(image.data.buffer)), "width": WIDTH, "height": HEIGHT } };
        for (const interpolation of ["bilinear", "nearest", "area"]) {
            for (const fit of ["fill", "cover", "contain"]) {
                // [3, 4] with "cover" puts centres on edges: nearest takes the later pixel.
                for (const size of [[7, 11], [3, 4], [HEIGHT, WIDTH], [4, 4]]) {
                    for (const [label, source] of Object.entries(sources)) {
                        for (const dtype of ["float32", "uint8"]) {
                            const what = `${label}, ${interpolation}, ${fit} to [${size}], ${dtype}`;
                            const options = { "channels": 4, size, fit, interpolation, dtype };
                            const [onGpu, onHost] = [await gw.data.Tensor.fromPixels(source, { ...options, resource }), await gw.data.Tensor.fromPixels(image, options)];
                            same(onGpu.shape, [...size, 4], `${what}: shape`);
                            const [gpuValues, hostValues] = [Array.from(await onGpu.data()), Array.from(await onHost.data())];
                            if (interpolation === "nearest") {
                                same(gpuValues, hostValues, what);
                            } else {
                                closeEnough(gpuValues, hostValues, dtype, what);
                            }
                            [onGpu, onHost].forEach((tensor) => tensor.dispose());
                        }
                    }
                }
            }
        }
        // Area shrinking by 8: 64 or more pixels a value.
        const large = { "data": Uint8Array.from({ "length": 40 * 24 * 4 }, (_, k) => (k * 53 + (k >> 6)) % 256), "width": 40, "height": 24 };
        for (const fit of ["fill", "cover", "contain"]) {
            const options = { "channels": 3, "size": [3, 5], fit, "interpolation": "area" };
            const [onGpu, onHost] = [await gw.data.Tensor.fromPixels(large, { ...options, resource }), await gw.data.Tensor.fromPixels(large, options)];
            closeEnough(Array.from(await onGpu.data()), Array.from(await onHost.data()), "float32", `40 by 24 made 5 by 3, area, ${fit}`);
            [onGpu, onHost].forEach((tensor) => tensor.dispose());
        }
        // Widths at which float32 rounds a centre on an edge to the earlier pixel, with or without
        // a fused multiply-add: whole numbers take the later one, as the host does.
        const strip = { "data": Uint8Array.from({ "length": 14 * 2 * 4 }, (_, k) => (k * 37) % 256), "width": 14, "height": 2 };
        for (const width of [11, 23, 31]) {
            const options = { "channels": 4, "size": [2, width], "interpolation": "nearest" };
            const [onGpu, onHost] = [await gw.data.Tensor.fromPixels(strip, { ...options, resource }), await gw.data.Tensor.fromPixels(strip, options)];
            same(Array.from(await onGpu.data()), Array.from(await onHost.data()), `14 pixels to ${width}, nearest`);
            [onGpu, onHost].forEach((tensor) => tensor.dispose());
        }
        if (configuration.backend === "webgl2" || gl.getExtension("OES_texture_float")) {
            const floats = new Float32Array([-1.5, 1000.25, 0.125, 3, 2 ** -20, -7, 65504.5, 0.1]);
            const texture = appTexture(gl, 2, 1, floats, true);
            for (const interpolation of ["bilinear", "nearest", "area"]) {
                const expected = new Float64Array(3 * 5 * 4);
                sampleImage((x, y, c) => floats[x * 4 + c], 2, 1, resizing(2, 1, [3, 5], "fill", interpolation), 4, expected, 0, false);
                const tensor = await gw.data.Tensor.fromPixels({ texture, "width": 2, "height": 1, "format": "rgba32float" }, { resource, "channels": 4, "size": [3, 5], interpolation });
                closeEnough(Array.from(await tensor.data()), Array.from(expected), "float32", `rgba32float, made 5 by 3, ${interpolation}`);
                tensor.dispose();
            }
        }
    } finally {
        await gw.backend.removeResource(resource);
    }
});

// "contain" with bilinear and area told what is outside the image from the centre in floats: on
// the image's edge, float32 on the GPU and float64 on the host rounded to different sides, one
// giving 0 and the other the edge's pixel. Now each compares the pixel's column and row.
add("contain leaves the same pixels 0 on the GPU and the host where a centre is on the image's edge", async (configuration) => {
    const { gl, resource } = await sharedContext(configuration);
    try {
        // 28 by 28, no pixel near 0: made 9 wide in the middle of 12, 14, 20, 24 and 28, a centre
        // is on each edge (and on the top and bottom edges, the other way round).
        const data = Uint8Array.from({ "length": 28 * 28 * 4 }, (_, k) => 100 + ((k * 31 + (k >> 7)) % 156));
        const image = { data, "width": 28, "height": 28 };
        const texture = { "texture": appTexture(gl, 28, 28, data), "width": 28, "height": 28 };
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
    } finally {
        await gw.backend.removeResource(resource);
    }
});

// Nearest's index is whole-number arithmetic, which GLSL ES 1.00 has in floats: beyond 2^24 it
// took a neighbouring pixel (3179 pixels made 2649: column 2646 took pixel 3176, not 3175). There
// the shader reads the host's indices from a table.
add("nearest takes the host's pixels of an image thousands of pixels long, whose arithmetic passes 2^24", async (configuration) => {
    const { gl, resource } = await sharedContext(configuration);
    try {
        const most = gl.getParameter(gl.MAX_TEXTURE_SIZE);
        for (const [width, height, size] of [[3179, 2, [2, 2649]], [2, 3179, [2649, 2]], [3179, 2, [3, 2649]], [3762, 1, [1, 7717]], [3000, 2, [2, 2000]]]) {
            if (Math.max(width, height, ...size) > most) {
                continue;
            }
            // Neighbouring pixels differ, so that a neighbour's value shows.
            const data = new Uint8Array(width * height * 4);
            for (let p = 0; p < width * height; p++) {
                data.set([p % 251, (p >> 3) % 256, (p * 7) % 256, 255], p * 4);
            }
            const image = { data, width, height };
            for (const fit of ["fill", "contain"]) {
                const options = { "channels": 3, size, fit, "interpolation": "nearest", "dtype": "uint8" };
                const [onGpu, onHost] = [await gw.data.Tensor.fromPixels(image, { ...options, resource }), await gw.data.Tensor.fromPixels(image, options)];
                const [gpuValues, hostValues] = [await onGpu.data(), await onHost.data()];
                const wrong = gpuValues.findIndex((value, k) => value !== hostValues[k]);
                check(wrong < 0 && gpuValues.length === hostValues.length, `${width} by ${height} made [${size}], ${fit}: value ${wrong} is ${gpuValues[wrong]}, not ${hostValues[wrong]}`);
                [onGpu, onHost].forEach((tensor) => tensor.dispose());
            }
        }
    } finally {
        await gw.backend.removeResource(resource);
    }
});

add("the application's texture becomes a tensor, 8-bit and float, its filtering and edges left as they were", async (configuration) => {
    const { gl, resource } = await sharedContext(configuration);
    try {
        const bytes = new Uint8Array(Array.from({ "length": 3 * 2 * 4 }, (_, k) => (k * 23) % 256));
        const texture = appTexture(gl, 3, 2, bytes);
        const tensor = await gw.data.Tensor.fromPixels({ texture, "width": 3, "height": 2 }, { resource, "channels": 4 });
        same(Array.from(await tensor.data()), Array.from(bytes), "rgba8unorm: its bytes");
        tensor.dispose();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        same([gl.TEXTURE_MIN_FILTER, gl.TEXTURE_WRAP_S].map((name) => gl.getTexParameter(gl.TEXTURE_2D, name)), [gl.LINEAR, gl.REPEAT], "its parameters");
        if (configuration.backend === "webgl2" || gl.getExtension("OES_texture_float")) {
            const floats = new Float32Array([-1.5, 1000.25, 0.125, 3, 2 ** -20, -7, 65504.5, 0.1]);
            const floatTexture = appTexture(gl, 2, 1, floats, true);
            const values = await gw.data.Tensor.fromPixels({ "texture": floatTexture, "width": 2, "height": 1, "format": "rgba32float" }, { resource, "channels": 4 });
            same(Array.from(await values.data()), Array.from(floats), "rgba32float: its values");
            values.dispose();
        }
        await rejects(gw.data.Tensor.fromBuffer({ "size": 16, "usage": 4, "mapAsync": () => {} }, [2], { resource }),
            (error) => error instanceof TypeError && (configuration.backend === "webgl2" ? /WebGLBuffer of its resource's context/ : /"webgl2" resource/).test(error.message), "a GPUBuffer on WebGL");
        const other = newCanvas(1, 1).getContext(NAMES[configuration.backend]);
        await rejects(gw.data.Tensor.fromPixels({ "texture": appTexture(other, 1, 1, new Uint8Array(4)), "width": 1, "height": 1 }, { resource }),
            (error) => error instanceof TypeError && /not a texture of the resource's context/.test(error.message), "a texture of another context");
    } finally {
        await gw.backend.removeResource(resource);
    }
});

add("a tensor on the GPU draws into the application's texture and the canvas as the host draws into an ImageData", async (configuration) => {
    const { gl, canvas, resource } = await sharedContext(configuration, [4, 3]);
    try {
        const nan = configuration.backend === "webgl2" ? NaN : 0;
        for (const channels of [1, 2, 3, 4]) {
            const values = Array.from({ "length": 3 * 4 * channels }, (_, k) => [k * 20.4, -5, 300, nan, 127.5][k % 5]);
            const host = new gw.data.Tensor(values, [3, 4, channels]);
            const onGpu = await host.to(resource);
            const expected = { "data": new Uint8ClampedArray(4 * 3 * 4), "width": 4, "height": 3 };
            await host.toPixels(expected);
            const texture = appTexture(gl, 4, 3, null);
            await onGpu.toPixels({ texture, "width": 4, "height": 3 });
            same(readPixels(gl, texture, 4, 3), Array.from(expected.data), `${channels} channels into a texture`);
            await onGpu.toPixels(canvas);
            const rows = readPixels(gl, null, 4, 3);
            const flipped = [2, 1, 0].flatMap((row) => rows.slice(row * 16, row * 16 + 16));
            same(flipped, Array.from(expected.data), `${channels} channels into the canvas, the first row at the top`);
            [host, onGpu].forEach((tensor) => tensor.dispose());
        }
        if (configuration.backend === "webgl2" && gl.getExtension("EXT_color_buffer_float")) {
            const values = [-1.5, 1000.25, 0.125, 3, 2, -7, 65504.5, 0.1];
            const host = new gw.data.Tensor(values, [1, 2, 4]);
            const onGpu = await host.to(resource);
            const texture = appTexture(gl, 2, 1, null, true);
            await onGpu.toPixels({ texture, "width": 2, "height": 1, "format": "rgba32float" });
            same(readPixels(gl, texture, 2, 1, true), values.map(Math.fround), "rgba32float: the values");
            [host, onGpu].forEach((tensor) => tensor.dispose());
        }
        const host = new gw.data.Tensor(new Float32Array(12), [3, 4, 1]);
        await rejects(host.toPixels(canvas), (error) => error instanceof TypeError && /has a WebGL or WebGPU context/.test(error.message), "a host tensor into the WebGL canvas");
        const onGpu = await host.to(resource);
        const flat = canvasOf(new ImageData(4, 3));
        await onGpu.toPixels(flat);
        same(Array.from(flat.getContext("2d").getImageData(0, 0, 1, 1).data), [0, 0, 0, 255], "a tensor on the GPU into a 2D canvas, read back");
        await rejects(onGpu.toPixels({ "data": new Uint8ClampedArray(4), "width": 1, "height": 1 }), (error) => error instanceof RangeError, "a target of another size");
        [host, onGpu].forEach((tensor) => tensor.dispose());
    } finally {
        await gw.backend.removeResource(resource);
    }
});

// The words of a WebGLBuffer of the application, as it reads them back.
function bufferWords(gl, buffer, size) {
    const words = new Uint8Array(size);
    gl.bindBuffer(gl.COPY_READ_BUFFER, buffer);
    gl.getBufferSubData(gl.COPY_READ_BUFFER, 0, words);
    gl.bindBuffer(gl.COPY_READ_BUFFER, null);
    return words;
}

add("a tensor on \"webgl2\" copies from and to the application's WebGLBuffer, at offsets, across texture rows", async (configuration) => {
    const { gl, resource } = await sharedContext(configuration);
    try {
        if (configuration.backend !== "webgl2") {
            await rejects(gw.data.Tensor.fromBuffer({}, [2], { resource }), (error) => error instanceof TypeError && /"webgl2" resource/.test(error.message), "WebGL 1 has no buffers to copy");
            return;
        }
        const buffer = gl.createBuffer();
        // Left bound as the application's vertex data, which transform feedback must not meet.
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, 8 + 35 * 4 + 16, gl.DYNAMIC_COPY);
        const random = new Random(9, "words");
        const cases = [
            ["float32", Array.from({ "length": 35 }, () => random.uniform() * 200 - 100).concat([NaN, -0]).slice(2)],
            ["int32", Array.from({ "length": 35 }, (_, k) => (k * 2654435761) | 0)],
            ["uint32", Array.from({ "length": 35 }, (_, k) => (k * 2654435761) >>> 0)],
            ["bool", Array.from({ "length": 35 }, (_, k) => k % 3 === 0 ? 1 : 0)]
        ];
        for (const [dtype, values] of cases) {
            const host = new gw.data.Tensor(values, [5, 7], { dtype });
            const bytes = await host.bytes();
            const words = dtype === "bool" ? new Uint8Array(new Uint32Array(Array.from(bytes)).buffer) : bytes;
            gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
            gl.bufferSubData(gl.ARRAY_BUFFER, 8, words);
            gl.enable(gl.RASTERIZER_DISCARD);
            const tensor = await gw.data.Tensor.fromBuffer(buffer, [5, 7], { resource, dtype, "offset": 8 });
            check(tensor.resource === resource && tensor.dtype === dtype, `${dtype}: where the tensor is`);
            same(Array.from(await tensor.data()), Array.from(await host.data()), `${dtype}: from offset 8`);
            gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
            await tensor.toBuffer(buffer, { "offset": 24 });
            same(Array.from(bufferWords(gl, buffer, 24 + 35 * 4).subarray(24)), Array.from(words), `${dtype}: into offset 24`);
            [host, tensor].forEach((each) => each.dispose());
        }
        gl.disable(gl.RASTERIZER_DISCARD);
        await rejects(gw.data.Tensor.fromBuffer(buffer, [2], { resource, "offset": 6 }), (error) => error instanceof RangeError, "an offset not a multiple of 4");
        await rejects(gw.data.Tensor.fromBuffer(buffer, [100], { resource }), (error) => error instanceof RangeError, "more than the buffer holds");
        await rejects(gw.data.Tensor.fromBuffer(buffer, [2], { resource, "dtype": "int8" }), (error) => error instanceof TypeError && /as they are/.test(error.message), "int8");
        const other = newCanvas(1, 1).getContext("webgl2");
        await rejects(gw.data.Tensor.fromBuffer(other.createBuffer(), [2], { resource }), (error) => error instanceof TypeError && /WebGLBuffer of its resource's context/.test(error.message), "a buffer of another context");
        const onHost = new gw.data.Tensor([1, 2], [2]);
        await rejects(onHost.toBuffer(buffer), (error) => error instanceof TypeError && /move the tensor there/.test(error.message), "a tensor on the host");
        onHost.dispose();
    } finally {
        await gw.backend.removeResource(resource);
    }
});
