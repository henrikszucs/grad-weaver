// For the tests of a BatchNormalization on two paths (share()): the model (twoPaths: the layer
// applied to two inputs, the results added), its samples, and one training step of it written out
// in float64 (stepByHand: the averages after the two updates in order, gamma and beta after SGD).
// Free of Node, so that a GPU case can use it too.

import gw from "../../src/index.js";

export const MOMENTUM = 0.9;
export const EPSILON = 1e-3;
export const RATE = 0.1;
export const FEATURES = 2;
// Four samples of two features for each path, and the targets.
export const LEFT = [0, 2, 1, -1, 2, 5, 5, 0];
export const RIGHT = [10, -3, 11, 4, 14, 0.5, 19, -8];
export const TARGETS = [1, 0, -1, 2, 0.5, 0.5, 3, -2];

/**
 * The options of a model whose one BatchNormalization ("norm") normalizes two inputs, its second
 * node ("twin") made by share(), and whose output is the sum of both. `first` says which node is
 * connected first ("norm" or "twin"), `flipped` gives Add the twin first.
 */
export function twoPaths({ first = "norm", flipped = false, optimizer = new gw.optimizers.SGD({ "learningRate": RATE }), layer = {} } = {}) {
    const left = new gw.layers.Input({ "shape": [FEATURES] });
    const right = new gw.layers.Input({ "shape": [FEATURES] });
    const norm = new gw.layers.BatchNormalization({ "name": "norm", "momentum": MOMENTUM, "epsilon": EPSILON, ...layer });
    const twin = norm.share({ "name": "twin" });
    if (first === "norm") {
        norm.connect(left);
        twin.connect(right);
    } else {
        twin.connect(right);
        norm.connect(left);
    }
    const sum = new gw.layers.Add().connect(...(flipped ? [twin, norm] : [norm, twin]));
    return { "inputs": [left, right], "outputs": [sum], "losses": [new gw.losses.MeanSquaredError()], optimizer };
}

/** The mean and the variance (over the samples, not Bessel's) of each feature of flat `values`. */
export function statistics(values, features = FEATURES) {
    const samples = values.length / features;
    const mean = Array.from({ "length": features }, (_, feature) => values.filter((_, index) => index % features === feature).reduce((a, b) => a + b) / samples);
    const variance = mean.map((each, feature) => values.filter((_, index) => index % features === feature).reduce((sum, value) => sum + (value - each) ** 2, 0) / samples);
    return { mean, variance };
}

/** A running average after one update: what it keeps of `average`, and the rest of `value`. */
export const moved = (average, value, momentum = MOMENTUM) => average.map((each, feature) => each * momentum + value[feature] * (1 - momentum));

/**
 * One training step of twoPaths() in float64, from averages `mean` and `variance`, gamma 1 and
 * beta 0: { movingMean, movingVariance, gamma, beta } after it. `paths` are the two batches in the
 * order of their updates.
 */
export function stepByHand({ paths = [LEFT, RIGHT], targets = TARGETS, mean = [0, 0], variance = [1, 1] } = {}) {
    const stats = paths.map((values) => statistics(values));
    // Each path normalized with the statistics of its own batch.
    const normalized = paths.map((values, path) => values.map((value, index) => (value - stats[path].mean[index % FEATURES]) / Math.sqrt(stats[path].variance[index % FEATURES] + EPSILON)));
    // The mean squared error's gradient by the output, which is the sum of the two paths.
    const byOutput = targets.map((target, index) => 2 * (normalized[0][index] + normalized[1][index] - target) / targets.length);
    const perFeature = (values) => Array.from({ "length": FEATURES }, (_, feature) => values.filter((_, index) => index % FEATURES === feature).reduce((a, b) => a + b));
    // Gamma and beta are one pair: the gradients of both paths add up.
    const byGamma = perFeature(byOutput.map((gradient, index) => gradient * (normalized[0][index] + normalized[1][index])));
    const byBeta = perFeature(byOutput.map((gradient) => 2 * gradient));
    return {
        // The second update starts from the first's result.
        "movingMean": moved(moved(mean, stats[0].mean), stats[1].mean),
        "movingVariance": moved(moved(variance, stats[0].variance), stats[1].variance),
        "gamma": byGamma.map((gradient) => 1 - RATE * gradient),
        "beta": byBeta.map((gradient) => 0 - RATE * gradient)
    };
}

/** A dataset of the samples above, in one batch (or batches of `batch`). */
export function twoPathDataset(batch = 4) {
    const cut = (values, index) => new gw.data.Tensor(values.slice(index * FEATURES, (index + 1) * FEATURES), [FEATURES]);
    const dataset = new gw.data.Dataset(async (index) => ({ "x": [cut(LEFT, index), cut(RIGHT, index)], "y": cut(TARGETS, index) }), { batch });
    dataset.add(0, 1, 2, 3);
    return dataset;
}

/** The weights of a model by name, as arrays. */
export async function weightsOf(model) {
    const tensors = await model.getWeights();
    const values = {};
    for (const [name, tensor] of Object.entries(tensors)) {
        values[name] = Array.from(await tensor.data());
        tensor.dispose();
    }
    return values;
}
