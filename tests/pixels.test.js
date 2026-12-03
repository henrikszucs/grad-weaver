// Tensors from and to pixels on the host (Tensor.fromPixels(), tensor.toPixels()): an ImageData
// (or anything of its shape) in and out, which needs no browser. The GPUs' ways, and the images,
// videos and canvases of a browser, are in tests/webgl-cases/pixels.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";

const { Tensor } = gw.data;

// An ImageData of 3 by 2 pixels: R = 10 * pixel, G = 100 + pixel, B = 200 + pixel, A = 255 - pixel.
function imageData() {
    const data = new Uint8ClampedArray(3 * 2 * 4);
    for (let p = 0; p < 6; p++) {
        data.set([10 * p, 100 + p, 200 + p, 255 - p], p * 4);
    }
    return { data, "width": 3, "height": 2 };
}

test("fromPixels() reads the stored numbers of an ImageData, the first channels, in the dtype", async () => {
    using rgb = await Tensor.fromPixels(imageData());
    assert.deepEqual(rgb.shape, [2, 3, 3]);
    assert.equal(rgb.dtype, "float32");
    assert.equal(rgb.resource, "host");
    assert.deepEqual(Array.from(await rgb.data()), [0, 100, 200, 10, 101, 201, 20, 102, 202, 30, 103, 203, 40, 104, 204, 50, 105, 205]);
    using gray = await Tensor.fromPixels(imageData(), { "channels": 1, "dtype": "uint8" });
    assert.equal(gray.dtype, "uint8");
    assert.deepEqual(Array.from(await gray.data()), [0, 10, 20, 30, 40, 50]);
    using rgba = await Tensor.fromPixels(imageData(), { "channels": 4 });
    assert.deepEqual(Array.from(await rgba.data()).slice(4, 8), [10, 101, 201, 254]);
    using batch = await Tensor.fromPixels([imageData(), imageData()], { "channels": 2 });
    assert.deepEqual(batch.shape, [2, 2, 3, 2]);
    assert.deepEqual(Array.from(await batch.data()).slice(12, 16), [0, 100, 10, 101]);
    using plain = await Tensor.fromPixels({ "data": new Uint8Array([1, 2, 3, 4]), "width": 1, "height": 1 }, { "resource": "host" });
    assert.deepEqual(Array.from(await plain.data()), [1, 2, 3]);
});

test("fromPixels() refuses what it cannot read, and says why", async () => {
    await assert.rejects(Tensor.fromPixels(imageData(), { "channels": 5 }), /"channels" is 1, 2, 3 or 4/);
    await assert.rejects(Tensor.fromPixels([]), /needs an image/);
    await assert.rejects(Tensor.fromPixels([imageData(), { "data": new Uint8ClampedArray(4), "width": 1, "height": 1 }]), /one size/);
    await assert.rejects(Tensor.fromPixels({ "data": new Uint8ClampedArray(5), "width": 1, "height": 1 }), /holds 4 bytes/);
    await assert.rejects(Tensor.fromPixels({ "texture": {}, "width": 2, "height": 2 }), /read on the resource that holds it/);
    await assert.rejects(Tensor.fromPixels({ "texture": {}, "width": 2, "height": 2, "format": "rgba8snorm" }), /format is one of/);
    await assert.rejects(Tensor.fromPixels("picture.png"), TypeError);
    if (typeof OffscreenCanvas !== "function") {
        await assert.rejects(Tensor.fromPixels({ "width": 2, "height": 2 }), /needs a canvas/);
    }
});

test("toPixels() writes an ImageData: gray, gray and alpha, color, color and alpha, rounded within 0 to 255", async () => {
    const target = () => ({ "data": new Uint8ClampedArray(2 * 4), "width": 2, "height": 1 });
    const cases = [
        [[1, 2, 1], [7.4, 300], [7, 7, 7, 255, 255, 255, 255, 255]],
        [[1, 1, 2, 2], [-3, 128, NaN, 9.5], [0, 0, 0, 128, 0, 0, 0, 10]],
        [[1, 2, 3], [1, 2, 3, 4, 5, 6], [1, 2, 3, 255, 4, 5, 6, 255]],
        [[1, 1, 2, 4], [1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 8]]
    ];
    for (const [shape, values, expected] of cases) {
        using tensor = new Tensor(values, shape);
        const into = target();
        await tensor.toPixels(into);
        assert.deepEqual(Array.from(into.data), expected, `shape [${shape}]`);
    }
    using wrong = new Tensor([1, 2, 3], [1, 3, 1]);
    await assert.rejects(wrong.toPixels(target()), /2 by 1 pixels, the tensor 3 by 1/);
    using five = new Tensor(new Float32Array(10), [1, 2, 5]);
    await assert.rejects(five.toPixels(target()), /channels 1 to 4/);
    using onHost = new Tensor([1, 2], [1, 2, 1]);
    await assert.rejects(onHost.toPixels({ "texture": {}, "width": 2, "height": 1 }), /move the tensor there/);
    await assert.rejects(onHost.toPixels(null), /draws into an ImageData/);
});

test("pixels go in and out as they were", async () => {
    const source = imageData();
    using tensor = await Tensor.fromPixels(source, { "channels": 4, "dtype": "uint8" });
    const copy = { "data": new Uint8ClampedArray(source.data.length), "width": 3, "height": 2 };
    await tensor.toPixels(copy);
    assert.deepEqual(copy.data, source.data);
});
