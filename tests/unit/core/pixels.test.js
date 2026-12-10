// Tensors from and to pixels on the host (Tensor.fromPixels(), tensor.toPixels()): an ImageData
// (or anything of its shape) in and out, which needs no browser. The GPUs' ways, and the images,
// videos and canvases of a browser, are in tests/cases/webgl/pixels.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { nearestIndex, resizing } from "../../../src/core/tensor/resize.js";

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

// An ImageData of `width` by `height` whose red channel is `reds`, row by row; green 0, blue 7,
// alpha 255.
function redImage(reds, width, height) {
    const data = new Uint8ClampedArray(width * height * 4);
    reds.forEach((red, p) => data.set([red, 0, 7, 255], p * 4));
    return { data, width, height };
}

test("fromPixels() resizes bilinearly with half-pixel centres: a 2 by 2 image made 4 by 4", async () => {
    const image = redImage([0, 100, 200, 40], 2, 2);
    using floats = await Tensor.fromPixels(image, { "channels": 1, "size": [4, 4] });
    assert.deepEqual(floats.shape, [4, 4, 1]);
    assert.deepEqual(Array.from(await floats.data()), [
        0, 25, 75, 100,
        50, 58.75, 76.25, 85,
        150, 126.25, 78.75, 55,
        200, 160, 80, 40
    ]);
    using bytes = await Tensor.fromPixels(image, { "channels": 1, "size": [4, 4], "dtype": "uint8" });
    assert.deepEqual(Array.from(await bytes.data()).slice(4, 12), [50, 59, 76, 85, 150, 126, 79, 55], "integers: the nearest, half up");
    using smaller = await Tensor.fromPixels(redImage([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150], 4, 4), { "channels": 1, "size": [2, 2] });
    assert.deepEqual(Array.from(await smaller.data()), [25, 45, 105, 125], "halved: the mean of each 2 by 2 block");
});

test("fromPixels()'s fit: fill stretches, cover keeps the middle, contain pads with 0", async () => {
    // 4 by 2, wide.
    const image = redImage([10, 20, 30, 40, 50, 60, 70, 80], 4, 2);
    using covered = await Tensor.fromPixels(image, { "channels": 1, "size": [2, 2], "fit": "cover" });
    assert.deepEqual(Array.from(await covered.data()), [20, 30, 60, 70], "cover: the middle two columns");
    using contained = await Tensor.fromPixels(image, { "channels": 4, "size": [4, 4], "fit": "contain" });
    const values = Array.from(await contained.data());
    assert.deepEqual(values.slice(0, 16), new Array(16).fill(0), "contain: a row of 0 above");
    assert.deepEqual(values.slice(16, 32), [10, 0, 7, 255, 20, 0, 7, 255, 30, 0, 7, 255, 40, 0, 7, 255], "then the image");
    assert.deepEqual(values.slice(48, 64), new Array(16).fill(0), "and a row of 0 below");
    using filled = await Tensor.fromPixels(image, { "channels": 1, "size": [2, 2] });
    assert.deepEqual(Array.from(await filled.data()), [15, 35, 55, 75], "fill: each pair of columns");
    for (const fit of ["fill", "cover", "contain"]) {
        using same = await Tensor.fromPixels(image, { "size": [2, 4], fit });
        using plain = await Tensor.fromPixels(image);
        assert.deepEqual(await same.data(), await plain.data(), `the image's own size, "${fit}"`);
    }
});

test("fromPixels() refuses a size or a fit it does not know", async () => {
    const image = redImage([1], 1, 1);
    for (const size of [[2], [0, 2], [2, 1.5], "2x2"]) {
        await assert.rejects(Tensor.fromPixels(image, { size }), /"size" is \[height, width\]/);
    }
    await assert.rejects(Tensor.fromPixels(image, { "size": [2, 2], "fit": "scale-down" }), /"fit" is "fill", "cover" or "contain"/);
});

test("fromPixels() with nearest takes the pixel under each centre, the later one on an edge", async () => {
    const nearest = (image, size, fit = "fill", channels = 1) => Tensor.fromPixels(image, { channels, size, fit, "interpolation": "nearest" });
    using larger = await nearest(redImage([0, 100, 200, 40], 2, 2), [4, 4]);
    assert.deepEqual(Array.from(await larger.data()), [0, 0, 100, 100, 0, 0, 100, 100, 200, 200, 40, 40, 200, 200, 40, 40], "each pixel repeated");
    using halved = await nearest(redImage([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150], 4, 4), [2, 2]);
    assert.deepEqual(Array.from(await halved.data()), [50, 70, 130, 150], "halved: the later pixel of each pair, whose edge the centre is on");
    using fourToThree = await nearest(redImage([10, 20, 30, 40], 4, 1), [1, 3]);
    assert.deepEqual(Array.from(await fourToThree.data()), [10, 30, 40], "4 to 3: the second centre at 2.0 exactly, the later pixel");
    const wide = redImage([10, 20, 30, 40, 50, 60, 70, 80], 4, 2);
    using covered = await nearest(wide, [2, 2], "cover");
    assert.deepEqual(Array.from(await covered.data()), [20, 30, 60, 70], "cover: the middle two columns");
    using contained = await nearest(wide, [4, 4], "contain", 2);
    assert.deepEqual(Array.from(await contained.data()), [0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 20, 0, 30, 0, 40, 0, 50, 0, 60, 0, 70, 0, 80, 0, 0, 0, 0, 0, 0, 0, 0, 0], "contain: 0 above and below");
    for (const fit of ["fill", "cover", "contain"]) {
        using same = await nearest(wide, [2, 4], fit, 4);
        using plain = await Tensor.fromPixels(wide, { "channels": 4 });
        assert.deepEqual(await same.data(), await plain.data(), `the image's own size, "${fit}"`);
    }
    await assert.rejects(Tensor.fromPixels(wide, { "size": [2, 2], "interpolation": "bicubic" }), /"interpolation" is "bilinear", "nearest" or "area"/);
});

test("fromPixels() with area takes the mean of the pixels each square covers, weighted by the part covered", async () => {
    const area = (image, size, fit = "fill", channels = 1, dtype = "float32") => Tensor.fromPixels(image, { channels, size, fit, dtype, "interpolation": "area" });
    const close = (actual, expected, label) => assert.ok(actual.length === expected.length && actual.every((value, k) => Math.abs(value - expected[k]) < 1e-9), `${label}: ${actual} is not ${expected}`);
    using thirds = await area(redImage([0, 30, 60, 90], 4, 1), [1, 3]);
    close(Array.from(await thirds.data(), Number), [7.5, 45, 82.5], "4 pixels to 3: a whole one and a third, two thirds each, a third and a whole one");
    using softer = await area(redImage([0, 90], 2, 1), [1, 3], "fill", 1, "uint8");
    assert.deepEqual(Array.from(await softer.data()), [0, 45, 90], "2 pixels to 3: the middle one across the edge, half of each");
    using repeated = await area(redImage([0, 90], 2, 1), [1, 4]);
    assert.deepEqual(Array.from(await repeated.data()), [0, 0, 90, 90], "2 pixels to 4: each inside one");
    using blocks = await area(redImage([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150], 4, 4), [2, 2]);
    assert.deepEqual(Array.from(await blocks.data()), [25, 45, 105, 125], "halved: the mean of each 2 by 2 block");
    const wide = redImage([10, 20, 30, 40, 50, 60, 70, 80], 4, 2);
    using contained = await area(wide, [4, 4], "contain", 2);
    assert.deepEqual(Array.from(await contained.data()), [0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 20, 0, 30, 0, 40, 0, 50, 0, 60, 0, 70, 0, 80, 0, 0, 0, 0, 0, 0, 0, 0, 0], "contain: 0 above and below");
    for (const fit of ["fill", "cover", "contain"]) {
        using same = await area(wide, [2, 4], fit, 4);
        using plain = await Tensor.fromPixels(wide, { "channels": 4 });
        assert.deepEqual(await same.data(), await plain.data(), `the image's own size, "${fit}"`);
    }
});

test("fromPixels() with contain decides in whole numbers what is outside: a centre on the image's edge, every interpolation", async () => {
    // 28 pixels made 9 wide, in the middle of 12, 14 and 20: a margin of 1.5, 2.5 and 5.5 pixels,
    // so that a centre is on each edge. On the left edge it is inside (the first pixel's), on the
    // right edge outside, as nearest takes the later pixel. In float64 the bilinear and the area
    // tests of the centre gave 0 on the left edge (-2.8e-17 < 0).
    const white = { "data": new Uint8Array(28 * 28 * 4).fill(255), "width": 28, "height": 28 };
    for (const [width, first, last] of [[12, 1, 9], [14, 2, 10], [20, 5, 13], [24, 7, 15], [28, 9, 17]]) {
        assert.deepEqual(resizing(28, 28, [9, width], "contain").inside, [[first, last], [0, 8]], `28 by 28 in [9, ${width}]`);
        for (const interpolation of ["bilinear", "nearest", "area"]) {
            using tensor = await Tensor.fromPixels(white, { "channels": 1, "size": [9, width], "fit": "contain", interpolation });
            const values = Array.from(await tensor.data());
            const expected = Array.from({ "length": 9 * width }, (_, k) => (k % width >= first && k % width <= last ? 255 : 0));
            assert.deepEqual(values, expected, `28 by 28 in [9, ${width}], ${interpolation}`);
        }
    }
    // The rows too, and an image narrower than a target pixel, whose centre no pixel has.
    assert.deepEqual(resizing(28, 28, [12, 9], "contain").inside, [[0, 8], [1, 9]]);
    const [columns] = resizing(1, 100, [10, 10], "contain").inside;
    assert.ok(columns[0] > columns[1], `no column inside: ${columns}`);
    // The columns inside are those whose nearest pixel is in the image; "fill" and "cover" have
    // all of them; and the scales are in lowest terms, which changes no index.
    for (let width = 1; width <= 24; width++) {
        for (let height = 1; height <= 5; height++) {
            for (let target = 1; target <= 24; target++) {
                for (const fit of ["fill", "cover", "contain"]) {
                    const resize = resizing(width, height, [3, target], fit);
                    const [first, last] = resize.inside[0];
                    const [a, b] = resize.scales[0];
                    const unreduced = fit === "fill" ? [width, target] : [a, b];
                    for (let t = 0; t < target; t++) {
                        const index = nearestIndex(t, target, width, [a, b]);
                        assert.equal(index, nearestIndex(t, target, width, unreduced));
                        assert.equal(t >= first && t <= last, index >= 0 && index < width, `${width} by ${height} in [3, ${target}], ${fit}, column ${t}`);
                    }
                    assert.ok(fit === "contain" || (first === 0 && last === target - 1));
                }
            }
        }
    }
    assert.deepEqual(resizing(3000, 10, [10, 2000]).scales[0], [3, 2]);
});
