// The layers that scale and cut: Resize (the op resize, to a size or by a factor), SpaceToDepth and
// DepthToSpace, Cropping1D to 3D and ZeroPadding1D to 3D, with values worked out by hand; each as
// its op; their names, options and defaults (Keras's), what they refuse, and a model of them that
// trains, saves and loads. The ops are checked in resample.test.js; Keras's own layers compute the
// same (keras-resizing.test.js, where Keras is installed).

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertSameValues, evaluate, newGraph } from "../../helpers/helpers.js";
import { chain, joined, predict } from "../../helpers/layer-models.js";
import { exportBytes } from "../../helpers/models.js";
import { numbers } from "../../helpers/recurrent-reference.js";

const { Resize, SpaceToDepth, DepthToSpace, Cropping1D, Cropping2D, Cropping3D, ZeroPadding1D, ZeroPadding2D, ZeroPadding3D } = gw.layers;

// What one layer makes of `values` of samples of `shape` (of `dtype`).
async function through(layer, shape, values, dtype = "float32") {
    const model = await joined([shape], (input) => layer.connect(input), [dtype]);
    const result = await predict(model, [values, [values.length / shape.reduce((a, b) => a * b), ...shape], dtype]);
    await model.dispose();
    return result;
}

const count = (length) => Array.from({ "length": length }, (_, index) => index + 1);

test("Resize: to a size or by a factor, along one to three axes, each layer its op", async () => {
    // Doubled, linear: half-pixel centres, the edges repeated.
    assert.deepEqual(await through(new Resize({ "size": 4 }), [2, 1], [0, 4]), { "shape": [1, 4, 1], "dtype": "float32", "values": [0, 1, 3, 4] });
    // Halved by area: the mean of each block of 2 x 2.
    const halved = await through(new Resize({ "scale": 0.5, "method": "area" }), [2, 4, 1], count(8));
    assert.deepEqual(halved, { "shape": [1, 1, 2, 1], "dtype": "float32", "values": [3.5, 5.5] });
    // Nearest by whole factors repeats, per axis; a factor's size rounds down, at least 1.
    const repeated = await through(new Resize({ "scale": [2, 1, 3], "method": "nearest" }), [1, 2, 1, 1], [7, 9]);
    assert.deepEqual(repeated, { "shape": [1, 2, 2, 3, 1], "dtype": "float32", "values": [7, 7, 7, 9, 9, 9, 7, 7, 7, 9, 9, 9] });
    assert.deepEqual((await through(new Resize({ "scale": 0.3 }), [3, 2], count(6))).shape, [1, 1, 2]);
    // Integers keep their dtype with nearest; the other filters give float32.
    assert.equal((await through(new Resize({ "size": 3, "method": "nearest" }), [2, 1], [1, 2], "int32")).dtype, "int32");
    assert.equal((await through(new Resize({ "size": 3 }), [2, 1], [1, 2], "int32")).dtype, "float32");

    const x = numbers(2 * 6 * 5 * 3, 5);
    for (const [options, size, method, antialias] of [[{ "size": [4, 9], "method": "lanczos3" }, [4, 9], "lanczos3", true], [{ "scale": 0.5, "method": "bicubic", "antialias": false }, [3, 2], "bicubic", false]]) {
        const layer = await through(new Resize(options), [6, 5, 3], x);
        const { graph, ops } = newGraph();
        const input = ops.input("x", [2, 6, 5, 3]);
        const [op] = await evaluate(graph, [ops.resize(input, size, method, antialias)], { "feeds": { "x": [x, [2, 6, 5, 3]] } });
        assert.deepEqual(layer.shape, op.shape);
        assertSameValues(layer.values, op.values);
    }
});

test("SpaceToDepth and DepthToSpace move blocks of pixels into channels and back, in TensorFlow's order", async () => {
    const image = count(16);
    const deep = await through(new SpaceToDepth({ "blockSize": 2 }), [2, 4, 2], image);
    assert.deepEqual(deep, { "shape": [1, 1, 2, 8], "dtype": "float32", "values": [1, 2, 3, 4, 9, 10, 11, 12, 5, 6, 7, 8, 13, 14, 15, 16] });
    assert.deepEqual(await through(new DepthToSpace({ "blockSize": 2 }), [1, 2, 8], deep.values), { "shape": [1, 2, 4, 2], "dtype": "float32", "values": image });
});

test("Cropping1D to 3D and ZeroPadding1D to 3D: one number, one per axis, or [before, after] per axis; Keras's defaults", async () => {
    assert.deepEqual(await through(new Cropping1D(), [5, 1], count(5)), { "shape": [1, 3, 1], "dtype": "float32", "values": [2, 3, 4] });
    assert.deepEqual((await through(new Cropping1D({ "cropping": [2, 0] }), [5, 1], count(5))).values, [3, 4, 5]);
    const image = count(12);
    assert.deepEqual(await through(new Cropping2D({ "cropping": [[1, 0], [0, 2]] }), [3, 4, 1], image), { "shape": [1, 2, 2, 1], "dtype": "float32", "values": [5, 6, 9, 10] });
    assert.deepEqual((await through(new Cropping2D({ "cropping": [1, 1] }), [3, 4, 1], image)).values, [6, 7]);
    assert.deepEqual((await through(new Cropping2D(), [3, 4, 1], image)).values, image);
    assert.deepEqual((await through(new Cropping3D(), [3, 3, 3, 1], count(27))).values, [14]);
    assert.deepEqual(await through(new ZeroPadding1D({ "padding": [0, 2] }), [2, 1], [5, 6]), { "shape": [1, 4, 1], "dtype": "float32", "values": [5, 6, 0, 0] });
    assert.deepEqual(await through(new ZeroPadding2D(), [1, 1, 1], [5]), { "shape": [1, 3, 3, 1], "dtype": "float32", "values": [0, 0, 0, 0, 5, 0, 0, 0, 0] });
    assert.deepEqual((await through(new ZeroPadding2D({ "padding": [[1, 0], [0, 1]] }), [1, 1, 2], [5, 6])).values, [0, 0, 0, 0, 5, 6, 0, 0]);
    assert.deepEqual((await through(new ZeroPadding3D({ "padding": [1, 0, 0] }), [1, 1, 1, 1], [5])).values, [0, 5, 0]);
    // Integers keep their dtype.
    assert.deepEqual(await through(new ZeroPadding1D(), [1, 1], [-3], "int8"), { "shape": [1, 3, 1], "dtype": "int8", "values": [0, -3, 0] });
});

test("the layers that scale and cut refuse options they cannot use, and inputs of another rank", async () => {
    assert.throws(() => new Resize(), /takes either "size" or "scale"/);
    assert.throws(() => new Resize({ "size": 3, "scale": 2 }), /takes either "size" or "scale"/);
    assert.throws(() => new Resize({ "size": 3, "method": "bilinearly" }), /"method" must be one of "nearest", "linear"/);
    assert.throws(() => new Resize({ "size": 3, "antialias": "yes" }), /"antialias" must be true or false/);
    assert.throws(() => new Resize({ "size": 3, "interpolation": "nearest" }), /Resize has no option "interpolation"/);
    await assert.rejects(chain([4, 4, 1], new Resize({ "size": [2, 2, 2] })), /"size" must be a whole number of at least 1, or two of them as \[height, width\]/);
    await assert.rejects(chain([4, 4, 1], new Resize({ "scale": [1, 2, 3] })), /"scale" must be a number above 0, or one per spatial axis/);
    // What they are is checked where the layer is created, not when a model is built with it.
    for (const scale of [[1, 0], -2, "2", [], [1, 1, 1, 1], NaN]) {
        assert.throws(() => new Resize({ scale, "name": "r" }), /Layer "r": "scale" must be a number above 0, or one per spatial axis/);
    }
    for (const size of ["big", 0, 2.5, [2, 0], [], [1, 2, 3, 4]]) {
        assert.throws(() => new Resize({ size, "name": "r" }), /Layer "r": "size" must be a whole number of at least 1, or one per spatial axis/);
    }
    await assert.rejects(chain([4], new Resize({ "size": 2 })), /scales sequences, images or volumes, channels last/);
    assert.throws(() => new SpaceToDepth(), /"blockSize" must be a whole number of at least 1/);
    await assert.rejects(chain([5, 4, 1], new SpaceToDepth({ "blockSize": 2 })), /a height and width that blocks of 2 divide/);
    await assert.rejects(chain([4, 4], new DepthToSpace({ "blockSize": 2 })), /needs images of shape \[height, width, channels\]/);
    assert.throws(() => new Cropping2D({ "cropping": [1, 2, 3] }), /"cropping" must be a whole number of at least 0, or \[height, width\] or \[\[top, bottom\], \[left, right\]\]/);
    assert.throws(() => new ZeroPadding1D({ "padding": -1 }), /"padding" must be a whole number of at least 0, or \[before, after\]/);
    assert.throws(() => new ZeroPadding3D({ "padding": [[1, 1], [1]] }), /"padding" must be a whole number/);
    await assert.rejects(chain([3, 3, 1], new Cropping2D({ "cropping": [[1, 2], [0, 0]] })), /cuts 3 rows from axis 1 of \[3, 3, 1\], which leaves none/);
    await assert.rejects(chain([3, 3, 1], new ZeroPadding1D()), /needs sequences of shape \[steps, channels\]/);
});

test("the layers that scale and cut name themselves after their type", () => {
    for (const [layer, name] of [
        [new Resize({ "size": 2 }), "resize"],
        [new SpaceToDepth({ "blockSize": 2 }), "spaceToDepth"],
        [new DepthToSpace({ "blockSize": 2 }), "depthToSpace"],
        [new Cropping1D(), "cropping1d"],
        [new Cropping3D(), "cropping3d"],
        [new ZeroPadding2D(), "zeroPadding2d"]
    ]) {
        assert.match(layer.name, new RegExp(`^${name}_\\d+$`));
    }
});

test("a model that scales, cuts and pads trains, saves and loads, and predicts the same", async () => {
    const image = new gw.layers.Input({ "shape": [12, 10, 2] });
    let x = new Resize({ "size": [8, 8], "method": "lanczos3" }).connect(image);
    x = new gw.layers.Conv2D({ "filters": 3, "kernelSize": 3, "activation": "relu" }).connect(new ZeroPadding2D().connect(x));
    x = new SpaceToDepth({ "blockSize": 2 }).connect(new Cropping2D({ "cropping": [[1, 1], [1, 1]] }).connect(x));
    x = new Resize({ "scale": 3, "method": "cubic" }).connect(new DepthToSpace({ "blockSize": 2 }).connect(x));
    const model = await gw.model.create({
        "inputs": [image],
        "outputs": [new gw.layers.Dense({ "units": 1 }).connect(new gw.layers.Flatten().connect(x))],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 })
    });
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(count(240).map((value) => Math.sin(value * (index + 1) / 9)), [12, 10, 2]),
        "y": new gw.data.Tensor([index % 2], [1])
    }), { "batch": 4 });
    dataset.add(0, 1, 2, 3, 4, 5, 6, 7);
    const history = await model.fit(dataset, { "epochs": 6 });
    assert.ok(history.at(-1).losses.train[0] < history[0].losses.train[0], `loss ${history[0].losses.train[0]} to ${history.at(-1).losses.train[0]}`);
    const loaded = await gw.model.import(await exportBytes(model));
    const probe = [count(480).map((value) => Math.cos(value)), [2, 12, 10, 2]];
    assert.deepEqual(await predict(loaded, probe), await predict(model, probe));
    await Promise.all([model.dispose(), loaded.dispose()]);
});
