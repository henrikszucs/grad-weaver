// The convolution and pooling layers: their options, shapes and values, and what they refuse.
// (Dense, Flatten and Input are tested with the model, in model.test.js.)

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../src/index.js";

// A model of `layers` in a row after an input of `shape`, which is not trained.
async function chain(shape, ...layers) {
    const input = new gw.layers.Input({ shape });
    let last = input;
    for (const layer of layers) {
        last = layer.connect(last);
    }
    return gw.model.create({ "inputs": [input], "outputs": [last], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
}

async function predict(model, values, shape) {
    const input = new gw.data.Tensor(values, shape);
    const output = await model.predict(input);
    const result = { "shape": output.shape, "values": Array.from(await output.data()) };
    input.dispose();
    output.dispose();
    return result;
}

test("Conv2D: its kernel and bias, and the shape of its result", async () => {
    const conv = new gw.layers.Conv2D({ "filters": 5, "kernelSize": [3, 2], "strides": 2, "padding": "same", "activation": "relu" });
    const model = await chain([8, 7, 3], conv);
    assert.deepEqual(conv.kernel.shape, [3, 2, 3, 5]);
    assert.deepEqual(conv.bias.shape, [5]);
    const result = await predict(model, new Float32Array(2 * 8 * 7 * 3).fill(1), [2, 8, 7, 3]);
    assert.deepEqual(result.shape, [2, 4, 4, 5]);
    assert.ok(result.values.every((value) => value >= 0), "relu");
    await model.dispose();

    const plain = new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3, "useBias": false });
    const valid = await chain([5, 5, 1], plain);
    assert.equal(plain.bias, null);
    assert.deepEqual((await predict(valid, new Float32Array(25), [1, 5, 5, 1])).shape, [1, 3, 3, 2]);
    await valid.dispose();
});

test("Conv2D refuses options it cannot use, and inputs that are not images", async () => {
    assert.throws(() => new gw.layers.Conv2D({ "filters": 0, "kernelSize": 3 }), /"filters" must be a positive integer/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2 }), /"kernelSize" must be a whole number/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2, "kernelSize": [3] }), /"kernelSize" must be a whole number/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3, "strides": 0 }), /"strides" must be a whole number/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3, "padding": "full" }), /"padding" must be "valid" or "same"/);
    assert.throws(() => new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3, "kernelInitializer": {} }), /"kernelInitializer" must be an initializer/);
    // Grey images need a channel axis: [height, width, 1].
    await assert.rejects(chain([8, 8], new gw.layers.Conv2D({ "filters": 2, "kernelSize": 3 })), /needs images of shape \[height, width, channels\] \(channels last\)/);
});

test("pooling: windows that do not overlap, and pooling over the whole image", async () => {
    // A 4 x 4 image with two channels: the second is the first times -1.
    const first = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    const values = first.flatMap((value) => [value, -value]);
    const max = await chain([4, 4, 2], new gw.layers.MaxPooling2D());
    assert.deepEqual(await predict(max, values, [1, 4, 4, 2]), { "shape": [1, 2, 2, 2], "values": [6, -1, 8, -3, 14, -9, 16, -11] });
    await max.dispose();
    const average = await chain([4, 4, 2], new gw.layers.AveragePooling2D({ "poolSize": [2, 4] }));
    assert.deepEqual(await predict(average, values, [1, 4, 4, 2]), { "shape": [1, 2, 1, 2], "values": [4.5, -4.5, 12.5, -12.5] });
    await average.dispose();
    const globalAverage = await chain([4, 4, 2], new gw.layers.GlobalAveragePooling2D());
    assert.deepEqual(await predict(globalAverage, values, [1, 4, 4, 2]), { "shape": [1, 2], "values": [8.5, -8.5] });
    await globalAverage.dispose();
    const globalMax = await chain([4, 4, 2], new gw.layers.GlobalMaxPooling2D());
    assert.deepEqual(await predict(globalMax, values, [1, 4, 4, 2]), { "shape": [1, 2], "values": [16, -1] });
    await globalMax.dispose();
});

test("pooling refuses images whose size is not a multiple of its window", async () => {
    await assert.rejects(chain([5, 4, 1], new gw.layers.MaxPooling2D()), /multiples of its window 2 x 2, but the image is 5 x 4/);
    await assert.rejects(chain([6, 6, 1], new gw.layers.AveragePooling2D({ "poolSize": 4 })), /multiples of its window 4 x 4/);
    await assert.rejects(chain([16], new gw.layers.GlobalAveragePooling2D()), /channels last/);
    assert.throws(() => new gw.layers.MaxPooling2D({ "poolSize": 0 }), /"poolSize" must be a whole number/);
});

test("the convolution and pooling layers name themselves after their type", () => {
    assert.match(new gw.layers.Conv2D({ "filters": 1, "kernelSize": 1 }).name, /^conv2d_\d+$/);
    assert.match(new gw.layers.MaxPooling2D().name, /^maxPooling2d_\d+$/);
    assert.match(new gw.layers.AveragePooling2D().name, /^averagePooling2d_\d+$/);
    assert.match(new gw.layers.GlobalAveragePooling2D().name, /^globalAveragePooling2d_\d+$/);
    assert.match(new gw.layers.GlobalMaxPooling2D().name, /^globalMaxPooling2d_\d+$/);
});
