// GroupNormalization, RMSNormalization and UnitNormalization: their values against the formulas,
// their variables, the axes they take, and what they refuse.

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../../src/index.js";
import { assertClose } from "../../helpers/helpers.js";
import { chain, passes } from "../../helpers/layer-models.js";

const { GroupNormalization, RMSNormalization, UnitNormalization } = gw.layers;
const count = (length, from = 0) => Array.from({ length }, (_, index) => index + from);
// The names of the variables of a model's layers (not the optimizer's).
const layerVariables = (result) => Object.keys(result.after).filter((name) => !name.startsWith("optimizer/"));

// Group normalization of samples [positions, channels] (channels last, flat), as the formula:
// each group of channels over every position, then gamma and beta per channel.
function grouped(values, samples, channels, groups, { epsilon = 1e-3, gamma = [], beta = [] } = {}) {
    const perSample = values.length / samples;
    const size = channels / groups;
    const groupOf = (index) => Math.floor((index % channels) / size);
    return values.map((value, index) => {
        const start = Math.floor(index / perSample) * perSample;
        const members = values.slice(start, start + perSample).filter((_, other) => groupOf(other) === groupOf(index));
        const mean = members.reduce((a, b) => a + b) / members.length;
        const variance = members.reduce((sum, member) => sum + (member - mean) ** 2, 0) / members.length;
        const channel = index % channels;
        return (value - mean) / Math.sqrt(variance + epsilon) * (gamma[channel] ?? 1) + (beta[channel] ?? 0);
    });
}

test("GroupNormalization: each group of channels of each sample, then gamma and beta per channel", () => {
    // Two samples of [2 positions, 4 channels] in 2 groups.
    const values = [1, 2, 3, 4, 5, 6, 7, 8, 0, 10, -3, 1, 2, 2, 9, 4];
    const layer = new GroupNormalization({ "groups": 2, "name": "group" });
    const variables = { "group/gamma": [1, 2, 1, 1], "group/beta": [0, 0, 10, 0] };
    const result = passes([2, 4], [layer], values, [2, 2, 4], { variables });
    assertClose(result.training, grouped(values, 2, 4, 2, { "gamma": variables["group/gamma"], "beta": variables["group/beta"] }));
    // It does not depend on the batch: the same while training and otherwise.
    assert.deepEqual(result.inference, result.training);
    assert.deepEqual(layer.gamma.shape, [4]);
    assert.deepEqual(layer.beta.shape, [4]);
    // One group normalizes a whole sample; a group per channel is instance normalization.
    for (const groups of [1, 4]) {
        assertClose(passes([2, 4], [new GroupNormalization({ groups })], values, [2, 2, 4]).training, grouped(values, 2, 4, groups));
    }
});

test("GroupNormalization of images, and of channels on another axis", () => {
    const values = count(2 * 3 * 3 * 6).map((index) => Math.sin(index * 1.7) * 4);
    assertClose(passes([3, 3, 6], [new GroupNormalization({ "groups": 3, "epsilon": 1e-5 })], values, [2, 3, 3, 6]).training, grouped(values, 2, 6, 3, { "epsilon": 1e-5 }));
    // Channels first, [4 channels, 3 positions]: the same as channels last, transposed.
    const first = count(12).map((index) => (index * 7) % 5);
    const last = count(3).flatMap((position) => count(4).map((channel) => first[channel * 3 + position]));
    const expected = grouped(last, 1, 4, 2);
    const transposed = count(4).flatMap((channel) => count(3).map((position) => expected[position * 4 + channel]));
    assertClose(passes([4, 3], [new GroupNormalization({ "groups": 2, "axis": 1 })], first, [1, 4, 3]).training, transposed);
});

test("GroupNormalization without gamma and beta, and what it refuses", async () => {
    const plain = new GroupNormalization({ "groups": 1, "center": false, "scale": false });
    assert.deepEqual(layerVariables(passes([2], [plain], [1, 3], [1, 2])), []);
    assert.equal(plain.gamma, null);
    assert.equal(plain.beta, null);
    await assert.rejects(chain([2, 4], new GroupNormalization({ "groups": 3 })), /splits 4 channels into 3 groups, which does not divide them \(input \[batch, 2, 4\]\)/);
    await assert.rejects(chain([4], new GroupNormalization({ "groups": 2, "axis": 0 })), /"axis" cannot be the batch dimension/);
    for (const groups of [0, 1.5, "2"]) {
        assert.throws(() => new GroupNormalization({ groups }), /"groups" must be a positive integer/);
    }
    assert.throws(() => new GroupNormalization({ "epsilon": 0 }), /"epsilon" must be a positive number/);
    assert.throws(() => new GroupNormalization({ "axis": [1] }), /"axis" must be an integer/);
});

test("RMSNormalization: divided by the root mean square, scaled per element, the mean not moved", () => {
    const rms = (row, scale, epsilon = 1e-6) => {
        const meanSquare = row.reduce((sum, value) => sum + value * value, 0) / row.length;
        return row.map((value, index) => value / Math.sqrt(meanSquare + epsilon) * scale[index]);
    };
    const layer = new RMSNormalization({ "name": "rms" });
    const result = passes([3], [layer], [1, 2, 3, 0, 0, 0], [2, 3], { "variables": { "rms/scale": [1, 2, 0.5] } });
    assertClose(result.training, [...rms([1, 2, 3], [1, 2, 0.5]), 0, 0, 0]);
    assert.deepEqual(result.inference, result.training);
    assert.deepEqual(layer.scale.shape, [3]);
    // Over two axes, one scale per element of them; along the last of [2, 3], one per feature.
    const values = [3, -1, 2, 0.5, 4, -2];
    const both = new RMSNormalization({ "axis": [1, 2], "epsilon": 0.1 });
    assertClose(passes([2, 3], [both], values, [1, 2, 3]).training, rms(values, [1, 1, 1, 1, 1, 1], 0.1));
    assert.deepEqual(both.scale.shape, [2, 3]);
    const rows = new RMSNormalization();
    assertClose(passes([2, 3], [rows], values, [1, 2, 3]).training, [...rms(values.slice(0, 3), [1, 1, 1]), ...rms(values.slice(3), [1, 1, 1])]);
    assert.deepEqual(rows.scale.shape, [3]);
});

test("UnitNormalization: each vector divided by its length, zeros kept, no variables", () => {
    const result = passes([2], [new UnitNormalization()], [3, 4, 0, 0, -5, 0], [3, 2]);
    assertClose(result.training, [0.6, 0.8, 0, 0, -1, 0]);
    assert.deepEqual(result.inference, result.training);
    assert.deepEqual(layerVariables(result), []);
    assertClose(passes([2, 2], [new UnitNormalization({ "axis": [1, 2] })], [1, 1, -1, 1], [1, 2, 2]).training, [0.5, 0.5, -0.5, 0.5]);
    // Integers become float32.
    const ints = passes([2], [new UnitNormalization()], [3, 4], [1, 2], { "dtype": "int32" });
    assert.equal(ints.dtype, "float32");
    assertClose(ints.training, [0.6, 0.8]);
});

test("RMSNormalization and UnitNormalization refuse axes and an epsilon they cannot use", async () => {
    for (const Type of [RMSNormalization, UnitNormalization]) {
        assert.throws(() => new Type({ "axis": [] }), /"axis" must be an integer or a non-empty array of integers/);
        assert.throws(() => new Type({ "axis": "last" }), /"axis" must be an integer or a non-empty array of integers/);
        await assert.rejects(chain([3], new Type({ "axis": [1, -1] })), /"axis" names the same axis twice/);
        await assert.rejects(chain([3], new Type({ "axis": 0 })), /"axis" cannot be the batch dimension/);
    }
    for (const epsilon of [0, -1, Infinity, "1e-6"]) {
        assert.throws(() => new RMSNormalization({ epsilon }), /"epsilon" must be a positive number/);
    }
});

test("the normalization layers name themselves after their type", () => {
    assert.match(new GroupNormalization().name, /^groupNormalization_\d+$/);
    assert.match(new RMSNormalization().name, /^rmsNormalization_\d+$/);
    assert.match(new UnitNormalization().name, /^unitNormalization_\d+$/);
});
