// The convolution layers beyond Conv2D: Conv1D (with "causal" padding) as Conv2D at height 1;
// Conv3D, as Conv2D on each frame where its kernel is one frame deep; the transposes, with the
// sizes Keras gives and values worked out by hand; padding as PyTorch's (zeros by number on each
// side, as ZeroPadding then "valid", and paddingMode, as the pad op); the depthwise and separable
// ones, their kernels' channel order, and a separable one as a depthwise one then a 1 x 1
// convolution; their weights, names and options, what they refuse, and a model of them that
// trains, saves and loads. Keras's own layers compute the same (keras-conv.test.js, where Keras
// is installed).

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertSameValues, evaluate, newGraph } from "../../helpers/helpers.js";
import { chain, predict } from "../../helpers/layer-models.js";
import { exportBytes } from "../../helpers/models.js";
import { Given, numbers } from "../../helpers/recurrent-reference.js";

const { Conv1D, Conv2D, Conv3D, Conv1DTranspose, Conv2DTranspose, Conv3DTranspose, DepthwiseConv1D, DepthwiseConv2D, SeparableConv1D, SeparableConv2D } = gw.layers;

// What one layer makes of `values` of samples of `shape`, and the layer.
async function through(layer, shape, values) {
    const model = await chain(shape, layer);
    const result = await predict(model, [values, [values.length / shape.reduce((a, b) => a * b), ...shape]]);
    await model.dispose();
    return result;
}

test("Conv1D: conv2d at height 1, with its kernel [size, in / groups, filters], and causal padding", async () => {
    // Taps 2 steps apart, all of the padding before the first step: step t sees t - 4, t - 2 and t.
    const causal = new Conv1D({ "filters": 1, "kernelSize": 3, "dilationRate": 2, "padding": "causal", "useBias": false, "kernelInitializer": new Given([1, 10, 100]) });
    assert.deepEqual(await through(causal, [6, 1], [1, 2, 3, 4, 5, 6]), { "shape": [1, 6, 1], "dtype": "float32", "values": [100, 200, 310, 420, 531, 642] });
    assert.deepEqual(causal.kernel.shape, [3, 1, 1]);

    // The same weights in a Conv2D of a row: the same values, bit for bit.
    const kernel = numbers(3 * 3 * 4, 1), bias = numbers(4, 2), x = numbers(2 * 9 * 6, 3);
    const settings = { "filters": 4, "padding": "same", "groups": 2, "activation": "relu", "kernelInitializer": new Given(kernel), "biasInitializer": new Given(bias) };
    const sequence = await through(new Conv1D({ ...settings, "kernelSize": 3, "strides": 2 }), [9, 6], x);
    const row = await through(new Conv2D({ ...settings, "kernelSize": [1, 3], "strides": [1, 2] }), [1, 9, 6], x);
    assert.deepEqual(sequence.shape, [2, 5, 4]);
    assert.deepEqual(row.shape, [2, 1, 5, 4]);
    assertSameValues(sequence.values, row.values, "Conv1D and Conv2D of a row");
});

test("Conv1DTranspose and Conv2DTranspose: the sizes Keras gives, and values worked out by hand", async () => {
    // [options, the result's height and width] for an image of 4 x 3.
    for (const [options, size] of [
        [{ "kernelSize": 3, "strides": 2, "padding": "same" }, [8, 6]],
        [{ "kernelSize": 3, "strides": 2 }, [9, 7]],
        [{ "kernelSize": 2, "strides": 3 }, [12, 9]],
        [{ "kernelSize": 3, "strides": 2, "padding": "same", "outputPadding": 1 }, [8, 6]],
        [{ "kernelSize": 4, "strides": 2, "padding": "same", "outputPadding": [1, 0] }, [7, 4]],
        [{ "kernelSize": [3, 2], "strides": [2, 3], "outputPadding": [1, 2] }, [10, 10]],
        [{ "kernelSize": 3, "dilationRate": 2, "padding": "same" }, [4, 3]]
    ]) {
        const layer = new Conv2DTranspose({ "filters": 5, ...options });
        assert.deepEqual((await through(layer, [4, 3, 2], numbers(24, 4))).shape, [1, ...size, 5], JSON.stringify(options));
        assert.deepEqual(layer.kernel.shape, [...layer.kernelSize, 5, 2]);
    }
    // Each step spreads over three results 2 apart: [1, 2, 3] with the kernel [1, 10, 100] gives
    // 1 · [1, 10, 100] at 0, 2 · [1, 10, 100] at 2 and 3 · [1, 10, 100] at 4, added.
    const spread = (padding) => new Conv1DTranspose({ "filters": 1, "kernelSize": 3, "strides": 2, padding, "useBias": false, "kernelInitializer": new Given([1, 10, 100]) });
    assert.deepEqual((await through(spread("valid"), [3, 1], [1, 2, 3])).values, [1, 10, 102, 20, 203, 30, 300]);
    // "same": the input's size times the stride, which leaves out the last.
    assert.deepEqual((await through(spread("same"), [3, 1], [1, 2, 3])).values, [1, 10, 102, 20, 203, 30]);
    // A padding of numbers is PyTorch's: that many positions taken off each end of "valid"'s,
    // and outputPadding's after the end; (4 - 1) · 2 + 3 - 2 + 1 = 8 rows, (3 - 1) · 2 + 3 - 2 = 5 columns.
    assert.deepEqual((await through(spread(1), [3, 1], [1, 2, 3])).values, [10, 102, 20, 203, 30]);
    const cropped = new Conv1DTranspose({ "filters": 1, "kernelSize": 3, "strides": 2, "padding": 1, "outputPadding": 1, "useBias": false, "kernelInitializer": new Given([1, 10, 100]) });
    assert.deepEqual((await through(cropped, [3, 1], [1, 2, 3])).values, [10, 102, 20, 203, 30, 300]);
    const image = new Conv2DTranspose({ "filters": 5, "kernelSize": 3, "strides": 2, "padding": 1, "outputPadding": [1, 0] });
    assert.deepEqual((await through(image, [4, 3, 2], numbers(24, 4))).shape, [1, 8, 5, 5]);
});

test("the convolutions pad as PyTorch's do: zeros by number before and after each axis, and paddingMode", async () => {
    const { ZeroPadding1D, ZeroPadding2D } = gw.layers;
    // A padding of numbers is ZeroPadding's then "valid", bit for bit.
    const kernel = numbers(3 * 3 * 2 * 4, 1), bias = numbers(4, 2), x = numbers(2 * 7 * 6 * 2, 3);
    const settings = () => ({ "filters": 4, "kernelSize": 3, "strides": 2, "kernelInitializer": new Given(kernel), "biasInitializer": new Given(bias) });
    for (const padding of [1, [1, 2], [[2, 0], [1, 1]]]) {
        const padded = await through(new Conv2D({ ...settings(), padding }), [7, 6, 2], x);
        const model = await chain([7, 6, 2], new ZeroPadding2D({ padding }), new Conv2D(settings()));
        const apart = await predict(model, [x, [2, 7, 6, 2]]);
        await model.dispose();
        assert.deepEqual(padded.shape, apart.shape);
        assertSameValues(padded.values, apart.values, JSON.stringify(padding));
    }
    const depthwise = await through(new DepthwiseConv2D({ "kernelSize": 3, "padding": [[0, 2], 1], "depthMultiplier": 2, "depthwiseInitializer": new Given(numbers(36, 5)) }), [7, 6, 2], x);
    const model = await chain([7, 6, 2], new ZeroPadding2D({ "padding": [[0, 2], [1, 1]] }), new DepthwiseConv2D({ "kernelSize": 3, "depthMultiplier": 2, "depthwiseInitializer": new Given(numbers(36, 5)) }));
    assertSameValues(depthwise.values, (await predict(model, [x, [2, 7, 6, 2]])).values, "depthwise");
    await model.dispose();
    // [before, after] of a sequence: all of it before is "causal".
    const taps = () => ({ "filters": 1, "kernelSize": 3, "dilationRate": 2, "useBias": false, "kernelInitializer": new Given([1, 10, 100]) });
    assert.deepEqual(await through(new Conv1D({ ...taps(), "padding": [4, 0] }), [6, 1], [1, 2, 3, 4, 5, 6]), await through(new Conv1D({ ...taps(), "padding": "causal" }), [6, 1], [1, 2, 3, 4, 5, 6]));
    const sequence = await chain([6, 1], new ZeroPadding1D({ "padding": [1, 3] }), new Conv1D(taps()));
    assert.deepEqual((await through(new Conv1D({ ...taps(), "padding": [1, 3] }), [6, 1], [1, 2, 3, 4, 5, 6])).values, (await predict(sequence, [[1, 2, 3, 4, 5, 6], [1, 6, 1]])).values);
    await sequence.dispose();

    // What paddingMode puts around [1, 2, 3, 4], seen through the kernel [1, 10, 100]: 2 | 1 2 3 4 | 3,
    // 1 | 1 2 3 4 | 4 and 4 | 1 2 3 4 | 1; with "same" as with 1.
    const kernelOf = (paddingMode, padding = 1) => new Conv1D({ "filters": 1, "kernelSize": 3, padding, paddingMode, "useBias": false, "kernelInitializer": new Given([1, 10, 100]) });
    for (const [mode, values] of [["zeros", [210, 321, 432, 43]], ["reflect", [212, 321, 432, 343]], ["replicate", [211, 321, 432, 443]], ["circular", [214, 321, 432, 143]]]) {
        assert.deepEqual((await through(kernelOf(mode), [4, 1], [1, 2, 3, 4])).values, values, mode);
        assert.deepEqual((await through(kernelOf(mode, "same"), [4, 1], [1, 2, 3, 4])).values, values, `${mode}, "same"`);
    }
    // An image reflected on each side, strided: the pad op, then "valid".
    const reflected = await through(new Conv2D({ ...settings(), "padding": [[1, 2], [2, 1]], "paddingMode": "reflect" }), [7, 6, 2], x);
    const { graph, ops } = newGraph();
    const input = ops.input("x", [2, 7, 6, 2]);
    const filtered = ops.conv2d(ops.pad(input, [0, 0, 1, 2, 2, 1, 0, 0], "reflect"), ops.constant(kernel, [3, 3, 2, 4]), [2, 2], "valid");
    const [expected] = await evaluate(graph, [ops.add(filtered, ops.constant(bias, [4]))], { "feeds": { "x": [x, [2, 7, 6, 2]] } });
    assert.deepEqual(reflected.shape, expected.shape);
    assertSameValues(reflected.values, expected.values, "reflect");

    assert.throws(() => new Conv2D({ "filters": 2, "kernelSize": 3, "paddingMode": "mirror" }), /"paddingMode" must be "zeros", "reflect", "replicate" or "circular"/);
    assert.throws(() => new Conv2DTranspose({ "filters": 2, "kernelSize": 3, "padding": 1, "paddingMode": "reflect" }), /a transposed convolution pads with zeros alone \("paddingMode" "zeros"\), as PyTorch's does/);
    assert.throws(() => new Conv2D({ "filters": 2, "kernelSize": 3, "padding": [1, 2, 3] }), /"padding" must be "valid" or "same", a whole number of at least 0, or \[height, width\] or \[\[top, bottom\], \[left, right\]\]/);
    assert.throws(() => new Conv1D({ "filters": 2, "kernelSize": 3, "padding": -1 }), /"padding" must be "valid", "same" or "causal", a whole number of at least 0, or \[before, after\]/);
    assert.throws(() => new Conv3D({ "filters": 2, "kernelSize": 3, "padding": [[1, 1], [1, 1]] }), /or \[depth, height, width\] or a pair \[before, after\] for each/);
    await assert.rejects(chain([3, 1], new Conv1DTranspose({ "filters": 1, "kernelSize": 2, "padding": 2 })), /with kernelSize \[2\], strides \[1\], padding \[\[2, 2\]\], an input of \[3\] positions gives a result of \[0\]/);
});

test("Conv3D and Conv3DTranspose: conv3d over volumes, Conv2D on each frame for a kernel one frame deep, and Keras's sizes", async () => {
    // Depth taps 2 frames apart: frame t sees frames t and t + 2.
    const deep = new Conv3D({ "filters": 1, "kernelSize": [2, 1, 1], "dilationRate": [2, 1, 1], "useBias": false, "kernelInitializer": new Given([1, 10]) });
    assert.deepEqual(await through(deep, [5, 1, 1, 1], [1, 2, 3, 4, 5]), { "shape": [1, 3, 1, 1, 1], "dtype": "float32", "values": [31, 42, 53] });
    assert.deepEqual(deep.kernel.shape, [2, 1, 1, 1, 1]);

    // A kernel one frame deep is a Conv2D of each frame, bit for bit.
    const kernel = numbers(3 * 3 * 2 * 4, 21), bias = numbers(4, 22), x = numbers(2 * 3 * 6 * 5 * 4, 23);
    const settings = { "filters": 4, "padding": "same", "strides": 2, "groups": 2, "activation": "relu", "kernelInitializer": new Given(kernel), "biasInitializer": new Given(bias) };
    const volume = await through(new Conv3D({ ...settings, "kernelSize": [1, 3, 3], "strides": [1, 2, 2] }), [3, 6, 5, 4], x);
    const frames = await through(new gw.layers.TimeDistributed({ "layer": new Conv2D({ ...settings, "kernelSize": 3 }) }), [3, 6, 5, 4], x);
    assert.deepEqual(volume.shape, [2, 3, 3, 3, 4]);
    assertSameValues(volume.values, frames.values, "Conv3D one frame deep and Conv2D of each frame");

    // [options, the result's depth, height and width] for a volume of 3 x 4 x 2.
    for (const [options, size] of [
        [{ "kernelSize": 3, "strides": 2, "padding": "same" }, [6, 8, 4]],
        [{ "kernelSize": [2, 3, 3], "strides": [3, 2, 1] }, [9, 9, 4]],
        [{ "kernelSize": 3, "strides": [2, 2, 3], "padding": "same", "outputPadding": [1, 0, 2] }, [6, 7, 6]],
        [{ "kernelSize": 2, "dilationRate": [2, 1, 1], "padding": "same" }, [3, 4, 2]]
    ]) {
        const layer = new Conv3DTranspose({ "filters": 2, ...options });
        assert.deepEqual((await through(layer, [3, 4, 2, 3], numbers(72, 24))).shape, [1, ...size, 2], JSON.stringify(options));
        assert.deepEqual(layer.kernel.shape, [...layer.kernelSize, 2, 3]);
    }
    // Each frame spreads over three frames 2 apart, as Conv1DTranspose spreads a step.
    const spread = new Conv3DTranspose({ "filters": 1, "kernelSize": [3, 1, 1], "strides": [2, 1, 1], "useBias": false, "kernelInitializer": new Given([1, 10, 100]) });
    assert.deepEqual((await through(spread, [3, 1, 1, 1], [1, 2, 3])).values, [1, 10, 102, 20, 203, 30, 300]);
});

test("DepthwiseConv1D and DepthwiseConv2D: each channel on its own, channel c's m-th result at c · multiplier + m", async () => {
    const pixel = new DepthwiseConv2D({ "kernelSize": 1, "depthMultiplier": 2, "useBias": false, "depthwiseInitializer": new Given([2, 3, 5, 7]) });
    assert.deepEqual((await through(pixel, [1, 1, 2], [10, 100])).values, [20, 30, 500, 700]);
    assert.deepEqual(pixel.kernel.shape, [1, 1, 1, 4]);
    // Taps [1, 10] for channel 0 and [2, 20] for channel 1, "same": the last step's second tap
    // falls in the padding.
    const steps = new DepthwiseConv1D({ "kernelSize": 2, "padding": "same", "depthwiseInitializer": new Given([1, 2, 10, 20]), "biasInitializer": new Given([0.5, -0.5]) });
    assert.deepEqual((await through(steps, [3, 2], [1, 100, 2, 200, 3, 300])).values, [21.5, 4199.5, 32.5, 6399.5, 3.5, 599.5]);
    assert.deepEqual(steps.kernel.shape, [2, 1, 2]);
    assert.deepEqual(steps.bias.shape, [2]);

    // A Conv2D of as many groups as channels with the same weights: the same values, bit for bit.
    const kernel = numbers(3 * 3 * 6, 5), x = numbers(2 * 6 * 5 * 3, 6);
    const settings = { "kernelSize": 3, "strides": [2, 1], "padding": "same", "dilationRate": [1, 2], "useBias": false };
    const depthwise = await through(new DepthwiseConv2D({ ...settings, "depthMultiplier": 2, "depthwiseInitializer": new Given(kernel) }), [6, 5, 3], x);
    const grouped = await through(new Conv2D({ ...settings, "filters": 6, "groups": 3, "kernelInitializer": new Given(kernel) }), [6, 5, 3], x);
    assert.deepEqual(depthwise.shape, [2, 3, 5, 6]);
    assertSameValues(depthwise.values, grouped.values, "DepthwiseConv2D and a grouped Conv2D");
});

test("SeparableConv1D and SeparableConv2D: a depthwise convolution, then a 1 x 1 one, then the bias", async () => {
    const depthwise = numbers(3 * 3 * 4, 7), pointwise = numbers(4 * 3, 8), bias = numbers(3, 9), x = numbers(2 * 7 * 6 * 2, 10);
    const separable = new SeparableConv2D({
        "filters": 3, "kernelSize": 3, "strides": 2, "padding": "same", "depthMultiplier": 2, "activation": "relu",
        "depthwiseInitializer": new Given(depthwise), "pointwiseInitializer": new Given(pointwise), "biasInitializer": new Given(bias)
    });
    const model = await chain([7, 6, 2], separable);
    assert.deepEqual([separable.depthwiseKernel.shape, separable.pointwiseKernel.shape, separable.bias.shape], [[3, 3, 1, 4], [1, 1, 4, 3], [3]]);
    const once = await predict(model, [x, [2, 7, 6, 2]]);
    await model.dispose();
    const parts = await chain([7, 6, 2],
        new DepthwiseConv2D({ "kernelSize": 3, "strides": 2, "padding": "same", "depthMultiplier": 2, "useBias": false, "depthwiseInitializer": new Given(depthwise) }),
        new Conv2D({ "filters": 3, "kernelSize": 1, "activation": "relu", "kernelInitializer": new Given(pointwise), "biasInitializer": new Given(bias) }));
    const twice = await predict(parts, [x, [2, 7, 6, 2]]);
    await parts.dispose();
    assert.deepEqual(once.shape, [2, 4, 3, 3]);
    assertSameValues(once.values, twice.values, "SeparableConv2D and its parts");

    const steps = new SeparableConv1D({ "filters": 5, "kernelSize": 2, "depthMultiplier": 3 });
    assert.deepEqual((await through(steps, [6, 2], numbers(12, 11))).shape, [1, 5, 5]);
    assert.deepEqual([steps.depthwiseKernel.shape, steps.pointwiseKernel.shape], [[2, 1, 6], [1, 6, 5]]);
});

test("the convolution layers refuse options they cannot use, and inputs of another rank", async () => {
    assert.throws(() => new Conv1D({ "filters": 2, "kernelSize": 3, "padding": "full" }), /"padding" must be "valid", "same" or "causal"/);
    assert.throws(() => new Conv2D({ "filters": 2, "kernelSize": 3, "padding": "causal" }), /"padding" must be "valid" or "same"/);
    assert.throws(() => new DepthwiseConv1D({ "kernelSize": 3, "padding": "causal" }), /"padding" must be "valid" or "same"/);
    assert.throws(() => new Conv1D({ "filters": 2, "kernelSize": [3, 3] }), /"kernelSize" must be a whole number of at least 1, or one of them as \[size\]/);
    assert.throws(() => new Conv3D({ "filters": 2, "kernelSize": [3, 3] }), /"kernelSize" must be a whole number of at least 1, or three of them as \[depth, height, width\]/);
    assert.throws(() => new Conv3D({ "filters": 2, "kernelSize": 3, "padding": "causal" }), /"padding" must be "valid" or "same"/);
    assert.throws(() => new Conv3DTranspose({ "filters": 2, "kernelSize": 3, "strides": [2, 1, 2], "outputPadding": [1, 1, 0] }), /"outputPadding" \[1, 1, 0\] must be less than "strides" \[2, 1, 2\]/);
    assert.throws(() => new Conv1D({ "filters": 3, "kernelSize": 3, "groups": 2 }), /"groups" must be a positive integer that divides "filters" \(3\)/);
    assert.throws(() => new Conv2DTranspose({ "filters": 2, "kernelSize": 3, "strides": 2, "outputPadding": 2 }), /"outputPadding" \[2, 2\] must be less than "strides" \[2, 2\]/);
    assert.throws(() => new Conv1DTranspose({ "filters": 2, "kernelSize": 3, "outputPadding": -1 }), /"outputPadding" must be a whole number of at least 0/);
    assert.throws(() => new Conv1DTranspose({ "filters": 2, "kernelSize": 3, "groups": 2 }), /Conv1DTranspose has no option "groups"/);
    assert.throws(() => new DepthwiseConv2D({ "kernelSize": 3, "depthMultiplier": 0 }), /"depthMultiplier" must be a positive integer/);
    assert.throws(() => new DepthwiseConv2D({ "kernelSize": 3, "filters": 4 }), /DepthwiseConv2D has no option "filters"/);
    assert.throws(() => new SeparableConv2D({ "kernelSize": 3 }), /"filters" must be a positive integer/);
    assert.throws(() => new SeparableConv1D({ "filters": 2, "kernelSize": 3, "pointwiseInitializer": {} }), /"pointwiseInitializer" must be an initializer/);
    await assert.rejects(chain([8, 8, 3], new Conv1D({ "filters": 2, "kernelSize": 3 })), /needs sequences of shape \[steps, channels\] \(channels last\), but got \[8, 8, 3\]/);
    await assert.rejects(chain([8, 3], new DepthwiseConv2D({ "kernelSize": 3 })), /needs images of shape \[height, width, channels\]/);
    await assert.rejects(chain([8, 8, 3], new Conv3D({ "filters": 2, "kernelSize": 3 })), /needs volumes of shape \[depth, height, width, channels\] \(channels last\), but got \[8, 8, 3\]/);
    await assert.rejects(chain([8, 3], new Conv1D({ "filters": 4, "kernelSize": 3, "groups": 2 })), /the 3 channels of its input \[8, 3\] do not split into 2 groups/);
});

test("the convolution layers name themselves after their type", () => {
    for (const [layer, name] of [
        [new Conv1D({ "filters": 1, "kernelSize": 1 }), "conv1d"],
        [new Conv1DTranspose({ "filters": 1, "kernelSize": 1 }), "conv1dTranspose"],
        [new Conv2DTranspose({ "filters": 1, "kernelSize": 1 }), "conv2dTranspose"],
        [new Conv3D({ "filters": 1, "kernelSize": 1 }), "conv3d"],
        [new Conv3DTranspose({ "filters": 1, "kernelSize": 1 }), "conv3dTranspose"],
        [new DepthwiseConv1D({ "kernelSize": 1 }), "depthwiseConv1d"],
        [new DepthwiseConv2D({ "kernelSize": 1 }), "depthwiseConv2d"],
        [new SeparableConv1D({ "filters": 1, "kernelSize": 1 }), "separableConv1d"],
        [new SeparableConv2D({ "filters": 1, "kernelSize": 1 }), "separableConv2d"]
    ]) {
        assert.match(layer.name, new RegExp(`^${name}_\\d+$`));
    }
});

test("models of the convolution layers train, save and load, and predict the same", async () => {
    const count = (length) => Array.from({ "length": length }, (_, index) => index);
    const make = (first) => gw.model.create({
        "inputs": [first],
        "outputs": [[
            new Conv1D({ "filters": 4, "kernelSize": 3, "padding": "causal", "activation": "relu" }),
            new DepthwiseConv1D({ "kernelSize": 3, "padding": "same", "depthMultiplier": 2 }),
            new SeparableConv1D({ "filters": 4, "kernelSize": 3, "strides": 2, "padding": "same", "activation": "relu" }),
            new Conv1DTranspose({ "filters": 2, "kernelSize": 3, "strides": 2, "padding": "same" })
        ].reduce((last, layer) => layer.connect(last), first)],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.02 })
    });
    const model = await make(new gw.layers.Input({ "shape": [8, 3] }));
    const dataset = new gw.data.Dataset(async (index) => ({
        "x": new gw.data.Tensor(count(24).map((value) => Math.sin(value + index)), [8, 3]),
        "y": new gw.data.Tensor(count(16).map((value) => Math.cos(value * index) / 2), [8, 2])
    }), { "batch": 4 });
    dataset.add(0, 1, 2, 3, 4, 5, 6, 7);
    const history = await model.fit(dataset, { "epochs": 8 });
    assert.ok(history.at(-1).losses.train[0] < history[0].losses.train[0], `loss ${history[0].losses.train[0]} to ${history.at(-1).losses.train[0]}`);
    const loaded = await gw.model.import(await exportBytes(model));
    const probe = [count(48).map((value) => Math.cos(value)), [2, 8, 3]];
    assert.deepEqual(await predict(loaded, probe), await predict(model, probe));
    await Promise.all([model.dispose(), loaded.dispose()]);

    // Images: depthwise, separable and transposed, as in a small decoder.
    const image = new gw.layers.Input({ "shape": [6, 6, 2] });
    let x = new DepthwiseConv2D({ "kernelSize": 3, "strides": 2, "padding": "same", "activation": "relu" }).connect(image);
    x = new SeparableConv2D({ "filters": 4, "kernelSize": 3, "padding": "same", "depthMultiplier": 2 }).connect(x);
    const decoded = await gw.model.create({ "inputs": [image], "outputs": [new Conv2DTranspose({ "filters": 1, "kernelSize": 3, "strides": 2, "padding": "same" }).connect(x)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam() });
    const reloaded = await gw.model.import(await exportBytes(decoded));
    const pictures = [count(144).map((value) => Math.sin(value / 3)), [2, 6, 6, 2]];
    const predicted = await predict(decoded, pictures);
    assert.deepEqual(predicted.shape, [2, 6, 6, 1]);
    assert.deepEqual(await predict(reloaded, pictures), predicted);
    await Promise.all([decoded.dispose(), reloaded.dispose()]);

    // Volumes: a clip made smaller and larger again.
    const clip = new gw.layers.Input({ "shape": [4, 4, 4, 1] });
    const encoded = new Conv3D({ "filters": 3, "kernelSize": 3, "strides": 2, "padding": "same", "activation": "relu" }).connect(clip);
    const restored = await gw.model.create({ "inputs": [clip], "outputs": [new Conv3DTranspose({ "filters": 1, "kernelSize": [2, 3, 3], "strides": 2, "padding": "same" }).connect(encoded)], "losses": [new gw.losses.MeanSquaredError()], "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }) });
    const clips = new gw.data.Dataset(async (index) => {
        const values = count(64).map((value) => Math.sin(value / 5 + index));
        return { "x": new gw.data.Tensor(values, [4, 4, 4, 1]), "y": new gw.data.Tensor(values, [4, 4, 4, 1]) };
    }, { "batch": 2 });
    clips.add(0, 1, 2, 3);
    const learned = await restored.fit(clips, { "epochs": 6 });
    assert.ok(learned.at(-1).losses.train[0] < learned[0].losses.train[0], `loss ${learned[0].losses.train[0]} to ${learned.at(-1).losses.train[0]}`);
    const again = await gw.model.import(await exportBytes(restored));
    const volumes = [count(128).map((value) => Math.cos(value / 7)), [2, 4, 4, 4, 1]];
    const made = await predict(restored, volumes);
    assert.deepEqual(made.shape, [2, 4, 4, 4, 1]);
    assert.deepEqual(await predict(again, volumes), made);
    await Promise.all([restored.dispose(), again.dispose()]);
});
