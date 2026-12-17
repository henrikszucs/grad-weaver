// What the accuracy benchmarks share (rounds-accuracy.mjs, gradient-accuracy.mjs): a benchmark's
// model trained for some epochs on given resources from given starting weights, then measured on
// its test samples; and the datasets' samples, read once.

import gw from "gradweaver";
import { isDownloaded, load } from "../../../datasets/index.mjs";
import { modelOf } from "../shared/gradweaver.mjs";
import { resultOf, samplesOf } from "../shared/workloads.mjs";

/** The samples of `benchmark`, with `trainCount`; null where its dataset is not downloaded. */
export async function accuracySamples(benchmark) {
    if (!(await isDownloaded(benchmark.dataset))) {
        return null;
    }
    const samples = await samplesOf(benchmark);
    const data = await load(benchmark.dataset, { "download": false });
    // Windows of text: an epoch as many as cover its training part (nine tenths) once.
    samples.trainCount = samples.kind === "tokens" ? Math.floor((0.9 * data.text.length) / samples.shape[0])
        : data.train?.count ?? data.rows.filter((_, index) => index % 5 !== 0).length;
    return samples;
}

/**
 * Trains a benchmark's model on `resources` for `epochs`, from the weights `start` (none: its own,
 * which it then returns), and measures it.
 */
export async function trained(benchmark, samples, resources, distribution, epochs, start, seed) {
    const model = await modelOf(gw, benchmark, samples, resources, undefined, undefined, distribution ? { distribution } : {});
    try {
        if (start) {
            // Each model numbers its layers anew: the weights are given in their order.
            const own = await model.getWeights();
            const names = Object.keys(own);
            Object.values(own).forEach((tensor) => tensor.dispose());
            await model.setWeights(Object.fromEntries(Object.values(start).map((tensor, index) => [names[index], tensor])));
        }
        // Token windows are int32, their targets a class number at every position.
        const ints = samples.kind === "tokens" ? { "dtype": "int32" } : {};
        const dataset = new gw.data.Dataset(async ({ x, y }) => ({
            "x": new gw.data.Tensor(x, samples.shape, ints), "y": new gw.data.Tensor(y, samples.kind === "tokens" ? samples.shape : [samples.outputs], ints)
        }), { "batch": benchmark.batch, "shuffle": true, seed });
        dataset.add(...samples.train(samples.trainCount));
        const begun = performance.now();
        if (epochs > 0) {
            await model.fit(dataset, { epochs });
        }
        const seconds = (performance.now() - begun) / 1000;
        const size = samples.shape.reduce((a, b) => a * b, 1);
        const values = new (samples.kind === "tokens" ? Int32Array : Float32Array)(samples.test.length * size);
        samples.test.forEach(({ x }, index) => values.set(x, index * size));
        const batch = new gw.data.Tensor(values, [samples.test.length, ...samples.shape], ints);
        const predicted = await model.predict(batch);
        const result = resultOf(samples, await predicted.data());
        [batch, predicted].forEach((tensor) => tensor.dispose());
        return { result, seconds, "weights": start ? null : await model.getWeights() };
    } finally {
        await model.dispose();
    }
}
