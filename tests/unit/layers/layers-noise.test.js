// The layers that change values only while the model trains, besides Dropout: SpatialDropout1D,
// 2D and 3D (whole channels), GaussianNoise, GaussianDropout and AlphaDropout. What they draw,
// that their draws follow the seed and the step, and what they refuse.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { chain, passes } from "../../helpers/layer-models.js";

const { SpatialDropout1D, SpatialDropout2D, SpatialDropout3D, GaussianNoise, GaussianDropout, AlphaDropout } = gw.layers;

const meanOf = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const varianceOf = (values) => {
    const mean = meanOf(values);
    return values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
};
const normals = (count, seed) => {
    const random = new Random(seed, "noise");
    return Array.from({ "length": count }, () => random.normal());
};

test("SpatialDropout1D, 2D and 3D drop whole channels of each sample while training", () => {
    for (const [Type, shape] of [[SpatialDropout1D, [12, 50]], [SpatialDropout2D, [3, 4, 50]], [SpatialDropout3D, [2, 3, 2, 50]]]) {
        const size = shape.reduce((a, b) => a * b);
        const ones = new Array(4 * size).fill(1);
        const result = passes(shape, [new Type({ "rate": 0.3 })], ones, [4, ...shape]);
        assert.deepEqual(result.inference, ones, Type.className);
        let dropped = 0;
        for (let sample = 0; sample < 4; sample++) {
            for (let channel = 0; channel < 50; channel++) {
                // Every position of a channel alike: dropped, or kept and scaled.
                const positions = Array.from({ "length": size / 50 }, (_, position) => result.training[sample * size + position * 50 + channel]);
                assert.ok(positions.every((value) => value === positions[0]), `${Type.className}: channel ${channel} of sample ${sample}`);
                assert.ok(positions[0] === 0 || positions[0] === Math.fround(1 / 0.7));
                dropped += positions[0] === 0 ? 1 : 0;
            }
        }
        assert.ok(dropped > 30 && dropped < 90, `${Type.className} dropped ${dropped} of 200 channels`);
    }
});

test("SpatialDropout follows its seed and the step, and refuses inputs of another rank", async () => {
    const values = new Array(2 * 3 * 40).fill(1);
    const draw = (options, step) => passes([3, 40], [new SpatialDropout1D({ "rate": 0.5, ...options })], values, [2, 3, 40], { step }).training;
    assert.deepEqual(draw({}, 1), draw({}, 1));
    assert.notDeepEqual(draw({}, 2), draw({}, 1));
    assert.notDeepEqual(draw({ "seed": 5 }, 1), draw({}, 1));
    // Without a rate, it passes values through.
    assert.deepEqual(passes([3, 40], [new SpatialDropout1D({ "rate": 0 })], values, [2, 3, 40]).training, values);
    await assert.rejects(chain([40], new SpatialDropout1D({ "rate": 0.5 })), /takes inputs of 3 dimensions with the batch first \(\[batch, \.\.\., channels\]\), but got \[batch, 40\]/);
    await assert.rejects(chain([4, 40], new SpatialDropout2D({ "rate": 0.5 })), /takes inputs of 4 dimensions/);
    assert.throws(() => new SpatialDropout3D({ "rate": 1 }), /"rate" must be a number from 0 up to, but not including, 1/);
    assert.throws(() => passes([2, 2], [new SpatialDropout1D({ "rate": 0.5 })], [1, 2, 3, 4], [1, 2, 2], { "dtype": "int32" }), /drops float values, but its input is int32/);
});

test("GaussianNoise adds normal noise of its deviation while training, and nothing otherwise", () => {
    const zeros = new Array(20000).fill(0);
    const result = passes([5000], [new GaussianNoise({ "stddev": 0.5 })], zeros, [4, 5000]);
    assert.deepEqual(result.inference, zeros);
    assert.ok(Math.abs(meanOf(result.training)) < 0.02, `mean ${meanOf(result.training)}`);
    assert.ok(Math.abs(Math.sqrt(varianceOf(result.training)) - 0.5) < 0.02, `deviation ${Math.sqrt(varianceOf(result.training))}`);
    // Normal: about 68% within one deviation, about 95% within two.
    const within = (limit) => result.training.filter((value) => Math.abs(value) < limit).length / zeros.length;
    assert.ok(Math.abs(within(0.5) - 0.6827) < 0.02, `within one deviation: ${within(0.5)}`);
    assert.ok(Math.abs(within(1) - 0.9545) < 0.01, `within two deviations: ${within(1)}`);
    assert.deepEqual(passes([3], [new GaussianNoise({ "stddev": 0 })], [1, 2, 3], [1, 3]).training, [1, 2, 3]);
});

test("GaussianDropout multiplies by normal noise of mean 1 and deviation sqrt(rate / (1 - rate))", () => {
    const ones = new Array(20000).fill(1);
    const result = passes([5000], [new GaussianDropout({ "rate": 0.2 })], ones, [4, 5000]);
    assert.deepEqual(result.inference, ones);
    assert.ok(Math.abs(meanOf(result.training) - 1) < 0.02, `mean ${meanOf(result.training)}`);
    assert.ok(Math.abs(Math.sqrt(varianceOf(result.training)) - 0.5) < 0.02, `deviation ${Math.sqrt(varianceOf(result.training))}`);
    assert.deepEqual(passes([3], [new GaussianDropout({ "rate": 0 })], [1, 2, 3], [1, 3]).training, [1, 2, 3]);
});

test("AlphaDropout keeps the mean and variance of SELU's outputs, dropping to SELU's smallest", () => {
    const values = normals(20000, 1);
    const rate = 0.2;
    const result = passes([5000], [new AlphaDropout({ rate })], values, [4, 5000]);
    assert.deepEqual(result.inference, values.map(Math.fround));
    assert.ok(Math.abs(meanOf(result.training)) < 0.03, `mean ${meanOf(result.training)}`);
    assert.ok(Math.abs(varianceOf(result.training) - 1) < 0.05, `variance ${varianceOf(result.training)}`);
    // Each value is a · x + b if kept, and a · (-alpha · scale) + b if dropped.
    const smallest = -1.6732632423543772 * 1.0507009873554805;
    const a = ((1 - rate) * (1 + rate * smallest ** 2)) ** -0.5;
    const b = -a * smallest * rate;
    let dropped = 0;
    result.training.forEach((value, index) => {
        const isDropped = Math.abs(value - (a * smallest + b)) < 1e-5;
        dropped += isDropped ? 1 : 0;
        assert.ok(isDropped || Math.abs(value - (a * values[index] + b)) < 1e-5, `[${index}]: ${value}`);
    });
    assert.ok(Math.abs(dropped / values.length - rate) < 0.02, `dropped ${dropped}`);
});

test("the noise layers follow their seed and the step, and keep a float's dtype", () => {
    for (const [Type, options] of [[GaussianNoise, { "stddev": 1 }], [GaussianDropout, { "rate": 0.5 }], [AlphaDropout, { "rate": 0.5 }]]) {
        const values = new Array(100).fill(1);
        const draw = (step, seed = 0) => passes([100], [new Type({ ...options, seed })], values, [1, 100], { step }).training;
        assert.deepEqual(draw(1), draw(1), Type.className);
        assert.notDeepEqual(draw(2), draw(1), Type.className);
        assert.notDeepEqual(draw(1, 3), draw(1), Type.className);
        const half = passes([4], [new Type(options)], [1, 2, 3, 4], [1, 4], { "dtype": "float16" });
        assert.equal(half.dtype, "float16", Type.className);
    }
});

test("the noise layers refuse options they cannot use, and inputs that are not floats", () => {
    for (const stddev of [-1, NaN, Infinity, "0.1", undefined]) {
        assert.throws(() => new GaussianNoise({ stddev }), /"stddev" must be a number from 0 up/);
    }
    for (const Type of [GaussianDropout, AlphaDropout]) {
        assert.throws(() => new Type({ "rate": 1 }), /"rate" must be a number from 0 up to, but not including, 1/);
        assert.throws(() => new Type({ "rate": 0.5, "seed": -1 }), /"seed" must be an integer from 0 to 4294967295/);
    }
    const ints = (layer) => passes([2], [layer], [1, 2], [1, 2], { "dtype": "int32" });
    assert.throws(() => ints(new GaussianNoise({ "stddev": 1 })), /adds noise to float values, but its input is int32/);
    assert.throws(() => ints(new GaussianDropout({ "rate": 0.5 })), /multiplies noise into float values, but its input is int32/);
    assert.throws(() => ints(new AlphaDropout({ "rate": 0.5 })), /drops float values, but its input is int32/);
});

test("the dropout and noise layers name themselves after their type", () => {
    const layers = [
        [new SpatialDropout1D({ "rate": 0.1 }), "spatialDropout1d"], [new SpatialDropout2D({ "rate": 0.1 }), "spatialDropout2d"],
        [new SpatialDropout3D({ "rate": 0.1 }), "spatialDropout3d"], [new GaussianNoise({ "stddev": 1 }), "gaussianNoise"],
        [new GaussianDropout({ "rate": 0.1 }), "gaussianDropout"], [new AlphaDropout({ "rate": 0.1 }), "alphaDropout"]
    ];
    for (const [layer, type] of layers) {
        assert.match(layer.name, new RegExp(`^${type}_\\d+$`));
    }
});
