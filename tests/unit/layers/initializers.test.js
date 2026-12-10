// The initializers (src/initializers/): the values of those that existed before VarianceScaling,
// pinned, so that no model's starting weights change; each distribution's mean and spread over a
// large shape, and nothing beyond two deviations for the truncated ones; the presets as
// VarianceScaling with their settings; the fans of each kind of kernel, as Keras's compute_fans;
// the same values from the same seed; the matrices; options refused; and the initializers in a
// layer. tests/reference/keras-initializers.test.js compares them with Keras's own.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { fansOf } from "../../../src/initializers/scaling.js";
import { layerOn } from "../../helpers/layer-models.js";

const { initializers } = gw;

// A hash of values' float64 bytes (FNV-1a): equal values, to the last bit, give equal hashes.
function hash(values) {
    const bytes = new Uint8Array(Float64Array.from(values).buffer);
    let h = 0x811c9dc5;
    for (const byte of bytes) {
        h = Math.imul(h ^ byte, 0x01000193) >>> 0;
    }
    return h.toString(16).padStart(8, "0");
}

// { mean, deviation, largest } of values: largest the largest distance from `center`, the mean
// of the distribution they are drawn from.
function spread(values, center = 0) {
    const list = Array.from(values);
    const mean = list.reduce((a, b) => a + b, 0) / list.length;
    const deviation = Math.sqrt(list.reduce((a, b) => a + (b - mean) ** 2, 0) / list.length);
    return { mean, deviation, "largest": Math.max(...list.map((value) => Math.abs(value - center))) };
}

const draw = (initializer, shape, seed = 7) => initializer.initialize(shape, new Random(seed, "drawn"));

test("the initializers that came before VarianceScaling start with the same values as before", () => {
    // Made with the initializers as they were before (2026-12-08), from Random(7, "pinned").
    const pinned = [
        ["HeNormal", {}, [30, 20], "19b30958"], ["HeNormal", {}, [3, 3, 4, 8], "fb386ced"], ["HeNormal", {}, [10], "366131fb"], ["HeNormal", {}, [], "f2703085"],
        ["GlorotUniform", {}, [30, 20], "e42d4110"], ["GlorotUniform", {}, [3, 3, 4, 8], "6878f38f"], ["GlorotUniform", {}, [10], "41fd7caf"], ["GlorotUniform", {}, [], "6e542fc2"],
        ["RandomUniform", { "min": -1, "max": 2 }, [30, 20], "e0ecd47f"],
        ["Orthogonal", { "gain": 1.5 }, [6, 4], "1d026493"], ["Orthogonal", { "gain": 1.5 }, [4, 6], "4baf788b"], ["Orthogonal", { "gain": 1.5 }, [2, 3, 5], "04695f05"],
        ["Zeros", {}, [3, 2], "c655ff85"], ["Ones", {}, [3, 2], "88cd59e5"]
    ];
    for (const [name, options, shape, expected] of pinned) {
        assert.equal(hash(new initializers[name](options).initialize(shape, new Random(7, "pinned"))), expected, `${name} [${shape}]`);
    }
});

test("the fans of each kind of kernel are Keras's", () => {
    const kernels = [
        ["a scalar", [], 1, 1], ["a bias", [10], 10, 10], ["Dense", [30, 20], 30, 20], ["Conv1D", [5, 4, 8], 20, 40],
        ["Conv2D", [3, 3, 4, 8], 36, 72], ["Conv3D", [2, 3, 3, 4, 8], 72, 144], ["DepthwiseConv2D", [3, 3, 16, 1], 144, 9]
    ];
    for (const [kind, shape, fanIn, fanOut] of kernels) {
        assert.deepEqual(fansOf(shape), { fanIn, fanOut }, kind);
    }
});

test("the distributions have their mean and spread, and the truncated ones nothing beyond two deviations", () => {
    const shape = [200, 100];
    const cases = [
        [new initializers.RandomNormal({ "mean": 1, "stddev": 0.5 }), 1, 0.5, Infinity],
        [new initializers.RandomNormal(), 0, 0.05, Infinity],
        [new initializers.TruncatedNormal({ "mean": -1, "stddev": 2 }), -1, 2 * 0.87962566103423978, 4],
        [new initializers.TruncatedNormal(), 0, 0.05 * 0.87962566103423978, 0.1],
        [new initializers.RandomUniform({ "min": 2, "max": 4 }), 3, 2 / Math.sqrt(12), 1]
    ];
    for (const [initializer, mean, deviation, largest] of cases) {
        const result = spread(draw(initializer, shape), mean);
        const name = `${initializer.constructor.className} ${JSON.stringify(initializer)}`;
        assert.ok(Math.abs(result.mean - mean) < deviation * 0.03, `${name}: mean ${result.mean}`);
        assert.ok(Math.abs(result.deviation / deviation - 1) < 0.03, `${name}: deviation ${result.deviation}, not ${deviation}`);
        assert.ok(result.largest <= largest + 1e-12, `${name}: ${result.largest} from the mean`);
    }
    assert.deepEqual(Array.from(draw(new initializers.RandomNormal({ "stddev": 0, "mean": 3 }), [4])), [3, 3, 3, 3]);
});

test("VarianceScaling: a variance of scale / n for each mode, from each distribution, within its bounds", () => {
    for (const [shape, fans] of [[[3, 3, 16, 32], { "fanIn": 144, "fanOut": 288, "fanAvg": 216 }], [[300, 100], { "fanIn": 300, "fanOut": 100, "fanAvg": 200 }]]) {
        for (const mode of ["fanIn", "fanOut", "fanAvg"]) {
            for (const distribution of ["truncatedNormal", "untruncatedNormal", "uniform"]) {
                const scale = 1.5;
                const variance = scale / fans[mode];
                const result = spread(draw(new initializers.VarianceScaling({ scale, mode, distribution }), shape));
                const name = `[${shape}] ${mode} ${distribution}`;
                assert.ok(Math.abs(result.mean) < Math.sqrt(variance) * 0.05, `${name}: mean ${result.mean}`);
                assert.ok(Math.abs(result.deviation ** 2 / variance - 1) < 0.06, `${name}: variance ${result.deviation ** 2}, not ${variance}`);
                const bound = { "truncatedNormal": 2 * Math.sqrt(variance) / 0.87962566103423978, "untruncatedNormal": Infinity, "uniform": Math.sqrt(3 * variance) }[distribution];
                assert.ok(result.largest <= bound * (1 + 1e-12), `${name}: ${result.largest} beyond ${bound}`);
            }
        }
    }
});

test("the presets are VarianceScaling with their settings, and take no setting of it", () => {
    const presets = {
        "GlorotUniform": [1, "fanAvg", "uniform"], "GlorotNormal": [1, "fanAvg", "truncatedNormal"], "HeNormal": [2, "fanIn", "untruncatedNormal"],
        "HeUniform": [2, "fanIn", "uniform"], "LecunNormal": [1, "fanIn", "truncatedNormal"], "LecunUniform": [1, "fanIn", "uniform"]
    };
    for (const [name, [scale, mode, distribution]] of Object.entries(presets)) {
        for (const shape of [[3, 3, 4, 8], [30, 20], [10]]) {
            assert.deepEqual(draw(new initializers[name](), shape), draw(new initializers.VarianceScaling({ scale, mode, distribution }), shape), `${name} [${shape}]`);
        }
        assert.throws(() => new initializers[name]({ "scale": 2 }), /has no option "scale"/);
    }
    // VarianceScaling's defaults are Keras's: 1, "fanIn", "truncatedNormal".
    assert.deepEqual(draw(new initializers.VarianceScaling(), [30, 20]), draw(new initializers.LecunNormal(), [30, 20]));
});

test("the same seed and stream give the same values, also where the truncated draws again", () => {
    for (const initializer of [new initializers.TruncatedNormal(), new initializers.GlorotNormal(), new initializers.RandomNormal(), new initializers.HeUniform()]) {
        const values = draw(initializer, [50, 40], 3);
        assert.deepEqual(draw(initializer, [50, 40], 3), values);
        assert.notDeepEqual(draw(initializer, [50, 40], 4), values);
    }
    // A truncated normal takes more numbers than it gives, so what comes after differs from a normal's.
    const random = new Random(1, "after");
    const other = new Random(1, "after");
    new initializers.TruncatedNormal().initialize([1000], random);
    new initializers.RandomNormal().initialize([1000], other);
    assert.notEqual(random.uniform(), other.uniform());
});

test("Constant and Identity", () => {
    assert.deepEqual(Array.from(draw(new initializers.Constant({ "value": -2.5 }), [2, 2])), [-2.5, -2.5, -2.5, -2.5]);
    assert.deepEqual(Array.from(draw(new initializers.Constant(), [3])), [0, 0, 0]);
    assert.deepEqual(Array.from(draw(new initializers.Identity(), [3, 3])), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
    assert.deepEqual(Array.from(draw(new initializers.Identity({ "gain": 2 }), [2, 3])), [2, 0, 0, 0, 2, 0]);
    assert.deepEqual(Array.from(draw(new initializers.Identity(), [3, 2])), [1, 0, 0, 1, 0, 0]);
    assert.throws(() => draw(new initializers.Identity(), [2, 2, 2]), /Identity starts matrices, of two dimensions/);
    assert.throws(() => draw(new initializers.Identity(), [4]), RangeError);
});

test("options out of range are refused with a TypeError that names them", () => {
    const refused = [
        [() => new initializers.VarianceScaling({ "scale": 0 }), /"scale" above 0/],
        [() => new initializers.VarianceScaling({ "scale": Infinity }), /"scale" above 0/],
        [() => new initializers.VarianceScaling({ "mode": "fan_in" }), /"mode" is one of "fanIn", "fanOut", "fanAvg", but got "fan_in"/],
        [() => new initializers.VarianceScaling({ "distribution": "normal" }), /"distribution" is one of/],
        [() => new initializers.VarianceScaling({ "gain": 1 }), /has no option "gain"/],
        [() => new initializers.VarianceScaling({ "mode": null }), /"mode" is one of/],
        [() => new initializers.RandomNormal({ "stddev": -1 }), /"stddev" of 0 or more/],
        [() => new initializers.TruncatedNormal({ "mean": NaN }), /finite number "mean"/],
        [() => new initializers.Constant({ "value": "1" }), /finite number "value"/],
        [() => new initializers.Identity({ "gain": Infinity }), /finite number "gain"/],
        [() => new initializers.Orthogonal({ "gain": null }), /finite number "gain"/]
    ];
    for (const [make, message] of refused) {
        assert.throws(make, (error) => error instanceof TypeError && message.test(error.message), String(message));
    }
});

test("a layer starts with the initializer it is given", () => {
    const conv = layerOn(new gw.layers.Conv2D({ "filters": 8, "kernelSize": 3, "kernelInitializer": new initializers.HeUniform({ "seed": 4 }) }), [[6, 6, 4]]);
    const limit = Math.sqrt(6 / 36);
    const kernel = conv.weight("kernel");
    assert.ok(kernel.every((value) => Math.abs(value) <= limit) && Math.max(...kernel.map(Math.abs)) > limit * 0.9, "HeUniform within sqrt(6 / fanIn)");
    conv.release();
    const dense = layerOn(new gw.layers.Dense({ "units": 3, "kernelInitializer": new initializers.Identity({ "gain": 0.5 }), "biasInitializer": new initializers.Constant({ "value": 0.25 }) }), [[3]]);
    assert.deepEqual(dense.weight("kernel"), [0.5, 0, 0, 0, 0.5, 0, 0, 0, 0.5]);
    assert.deepEqual(dense.weight("bias"), [0.25, 0.25, 0.25]);
    assert.deepEqual(dense.run([[1, 2, 3]], 1).values, [0.75, 1.25, 1.75]);
    dense.release();
});
