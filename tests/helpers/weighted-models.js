// A small model whose losses have weights, and samples with weights for it, for the tests of
// weighted losses on one resource, on several and on a GPU: free of Node.

import gw from "../../src/index.js";
import { Random } from "../../src/core/random.js";

/** Samples { x: 4 values, y: [a class number below 3, 2 values], weight }, from a seed. */
export function weightedSamples(count, seed = 11) {
    const random = new Random(seed, "weighted models");
    return Array.from({ "length": count }, (_, index) => ({
        "x": Array.from({ "length": 4 }, () => Math.fround(random.normal())),
        "y": [random.below(3), [Math.fround(random.normal()), Math.fround(random.normal())]],
        "weight": [1, 0.5, 2, 4, 0][index % 5]
    }));
}

/** A dataset of such samples; one without a weight gives none. */
export function weightedDataset(samples, options, dtype = "float32") {
    const dataset = new gw.data.Dataset(async ({ x, "y": [number, values], weight }) => ({
        "x": new gw.data.Tensor(x, [4], { dtype }),
        "y": [new gw.data.Tensor([number], [], { "dtype": "int32" }), new gw.data.Tensor(values, [2], { dtype })],
        ...(weight === undefined ? {} : { weight })
    }), options);
    dataset.add(...samples);
    return dataset;
}

/**
 * The options of model.create() for a model of two outputs, each with its loss: scores of 3 classes
 * (SparseSoftmaxCrossEntropy with the options `loss`) and 2 values (MeanSquaredError, whose
 * divisor is `divideBy`). `options` are model.create()'s own (sampleWeights, resources, ...).
 */
export function weightedModel({ loss = {}, divideBy = "weights", dtype = "float32", optimizer = new gw.optimizers.Adam({ "learningRate": 0.05 }), ...options }) {
    const initializer = (seed) => ({ "kernelInitializer": new gw.initializers.GlorotUniform({ seed }), dtype });
    const input = new gw.layers.Input({ "name": "values", "shape": [4], dtype });
    const hidden = new gw.layers.Dense({ "name": "hidden", "units": 6, "activation": "tanh", ...initializer(1) }).connect(input);
    const scores = new gw.layers.Dense({ "name": "scores", "units": 3, ...initializer(2) }).connect(hidden);
    const numbers = new gw.layers.Dense({ "name": "numbers", "units": 2, ...initializer(3) }).connect(hidden);
    return {
        "inputs": [input], "outputs": [scores, numbers],
        "losses": [new gw.losses.SparseSoftmaxCrossEntropy({ "name": "classes", ...loss }), new gw.losses.MeanSquaredError({ "name": "errors", divideBy })],
        "lossWeights": [1, 0.3], optimizer, ...options
    };
}

// The weighted models that a GPU trains beside the CPU: both divisors, every way to weigh a class.
const ONE_HOT = (number) => [0, 1, 2].map((each) => (each === number ? 1 : 0));
const VARIANTS = [
    { "loss": new gw.losses.SparseSoftmaxCrossEntropy({ "classWeights": [1, 5, 0.25], "ignoreClass": 2 }) },
    { "loss": new gw.losses.SparseSoftmaxFocalCrossEntropy({ "classWeights": [1, 5, 0.25], "divideBy": "samples" }) },
    { "loss": new gw.losses.SoftmaxCrossEntropy({ "classWeights": [1, 5, 0.25], "labelSmoothing": 0.1 }), "oneHot": true },
    { "loss": new gw.losses.BinaryCrossEntropy({ "positiveWeight": 4 }), "oneHot": true }
];

// Trains a variant on `resources`: { values, plan }: what it logs and evaluates to, and the plan of
// the first resource.
async function trainVariant({ loss, oneHot = false }, resources) {
    const options = weightedModel({ "sampleWeights": true, resources });
    const model = await gw.model.create({ ...options, "losses": [loss, options.losses[1]] });
    const dataset = new gw.data.Dataset(async ({ x, "y": [number, values], weight }) => ({
        "x": new gw.data.Tensor(x, [4]),
        "y": [oneHot ? new gw.data.Tensor(ONE_HOT(number), [3]) : new gw.data.Tensor([number], [], { "dtype": "int32" }), new gw.data.Tensor(values, [2])],
        weight
    }), { "batch": 8 });
    dataset.add(...weightedSamples(20));
    const logs = await model.fit(dataset, { "epochs": 3 });
    const values = [...logs.flatMap(({ losses }) => losses.train), ...(await model.evaluate(dataset)).losses];
    const plan = model.plan(resources[0]);
    await model.dispose();
    return { values, plan };
}

/**
 * Trains models with weighted losses on a GPU resource, and on it and a CPU resource together, and
 * compares what they log with the CPU's: calls check(condition, message). Resolves to the nodes of
 * the class losses that ran on the host, but for the sums in float64. (The other loss has only the
 * samples' weights, whose mean the host may take: they are fed from there, so no step waits.)
 */
export async function weightedTrainingAgrees(gpu, cpu, check) {
    const hosted = [];
    for (const variant of VARIANTS) {
        const expected = (await trainVariant(variant, [cpu])).values;
        for (const resources of [[gpu], [gpu, cpu]]) {
            const { values, plan } = await trainVariant(variant, resources);
            const label = `${variant.loss.constructor.typeName} on ${resources.length} resource(s)`;
            values.forEach((value, index) => check(Math.abs(value - expected[index]) < 1e-4, `${label}: ${value}, on the CPU ${expected[index]}`));
            hosted.push(...plan.nodes.filter((node) => node.layer === `loss:${variant.loss.name}` && /^(js|wasm)\./.test(node.kernel) && node.dtype !== "float64").map((node) => `${label}: ${node.op} (${node.dtype})`));
        }
    }
    return hosted;
}
