// Microbatches of a model in sections (step 15 of the distribution plan): a training batch is cut
// into parts, every part's gradient step starts at once, and each section takes the stages of the
// parts as they come, so that section 1 works on the second part while section 2 works on the first.
// The parts' gradients (and what the layers assign, batch normalization's statistics) are averaged,
// weighted by their sizes, in float64, and the update runs once on the sections, so the weights are
// never out of date. As with replicas, the results then differ from one resource's by the order of
// additions, and BatchNormalization and Dropout work per part.

import { Tensor, VALUES } from "../../../core/tensor/index.js";
import { splitBatch, weightedMean } from "../../batch-shares.js";
import { LEARNING_RATE } from "../../build/index.js";
import { batchFeeds, targetFeeds } from "../../feeds.js";
import { sharesOf } from "../shares.js";

/**
 * A training step of a model in sections (`built`, with its split training step) on `batch` in
 * `parts`, through `run(name, feeds, stores, batch, randomStep)` (Sections' run of a step, stage by
 * stage). `stores` are the pass's, `step` the training step and `learningRate` its rate. Resolves
 * to the step's loss sums.
 */
export async function trainInParts(run, built, batch, stores, { parts, step, learningRate }) {
    const { split } = built;
    const shares = splitBatch(batch, sharesOf(batch.size, new Array(Math.min(parts, batch.size)).fill(1)));
    const made = [];
    try {
        let divisors = {};
        if (split.divisors) {
            const values = await run("divisors", targetFeeds(batch, built), stores, batch.size, 0);
            made.push(...values);
            divisors = Object.fromEntries(split.divisorInputs.map((input, index) => [input, values[index]]));
        }
        // Every part at once, each drawing random numbers of its own (Dropout).
        const results = await Promise.all(shares.map((share, index) => run("gradients", { ...batchFeeds(share, built), ...divisors }, stores, share.size, step * shares.length + index)));
        results.forEach((fetched) => made.push(...fetched));
        const count = split.losses;
        const sums = new Array(count).fill(0).map((_, position) => results.reduce((sum, fetched) => sum + fetched[position][VALUES][0], 0));
        const changed = [...split.trained, ...split.assigned];
        const sizes = shares.map((share) => share.size);
        const means = changed.map(({ input }, position) => weightedMean(results.map((fetched) => fetched[count + position]), sizes, built.graph.inputs.get(input).dtype));
        made.push(...means);
        const rate = new Tensor([learningRate], [], { "dtype": "float64" });
        made.push(rate);
        made.push(...await run("update", { ...Object.fromEntries(changed.map(({ input }, position) => [input, means[position]])), [LEARNING_RATE]: rate }, stores, undefined, step));
        return sums;
    } finally {
        made.forEach((tensor) => tensor.dispose());
        shares.forEach((share) => [...share.x, ...share.y, ...share.weights].forEach((tensor) => tensor.dispose()));
    }
}
