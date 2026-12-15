// Models with phases for the tests of this folder (phases-*.test.js, averages-resources.test.js):
// the models, samples and readers of tests/helpers/phased-models.js (free of Node, which the GPU
// cases use too), and assertions that compare weights.

import assert from "node:assert/strict";
import { assertSameValues } from "../../helpers/helpers.js";

export { adam, adversaries, Difference, networkOf, oneNetwork, resourcesOf, samples, sgd, twoNetworks, wantedOf, weightFeeds, weightsOf, xOf } from "../../helpers/phased-models.js";

export function assertSameWeights(actual, expected, label) {
    assert.deepEqual(Object.keys(actual), Object.keys(expected), label);
    for (const name of Object.keys(expected)) {
        assertSameValues(actual[name], expected[name], `${label}: ${name}`);
    }
}

/** Fails unless every weight of `actual` is within `tolerance`, relative to 1 at least, of `expected`'s. */
export function assertWeightsClose(actual, expected, tolerance, label) {
    assert.deepEqual(Object.keys(actual), Object.keys(expected), label);
    for (const [name, values] of Object.entries(expected)) {
        values.forEach((value, index) => assert.ok(Math.abs(actual[name][index] - value) <= tolerance * Math.max(1, Math.abs(value)), `${label}: ${name}[${index}] is ${actual[name][index]}, not ${value}`));
    }
}
