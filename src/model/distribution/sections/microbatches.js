// Microbatches of a model in sections (step 15 of the distribution plan): a training batch is cut
// into parts, every part's gradient step starts at once, and each section takes the stages of the
// parts as they come, so that section 1 works on the second part while section 2 works on the first.
// The parts' gradients stay on the sections that hold their weights, where each part's gradient
// step adds them, times its size, to sums (build/split.js); what the layers assign (batch
// normalization's statistics) is averaged on the host, weighted by the sizes, in float64; and the
// update runs once on the sections, from the sums' mean, so the weights are never out of date and
// only the parts' values between sections travel. As with replicas, the results then differ from
// one resource's by the order of additions, and BatchNormalization and Dropout work per part.
// Evaluations and predictions are cut into parts too: an evaluation adds up the parts' loss sums
// (each part counts its metrics in the pass's accumulators), a prediction joins the parts' outputs
// along the batch. A model with phases (build/phases.js) runs each phase so, in turn.

import { Tensor, VALUES } from "../../../core/tensor/index.js";
import { splitBatch, weightedMean } from "../../batch-shares.js";
import { BATCH_WEIGHT, LEARNING_RATE } from "../../build/index.js";
import { batchFeeds, targetFeeds } from "../../feeds.js";
import { sharesOf } from "../shares.js";

/**
 * A training step of a model in sections (`built`, with its split training step) on `batch` in
 * `parts`, through `run(name, feeds, stores, batch, randomStep)` (Sections' run of a step, stage by
 * stage). `stores` are the pass's, `step` the training step and `learningRate` its rate. Of a
 * model with phases (build/phases.js), the split step of each phase that `runs` says, in turn on the same parts, with
 * its rate of `learningRate`, the next phase's gradients taken after the update of the one
 * before. `stale` (Sections'): which steps' sums of gradients to start again (splitInParts()).
 * Resolves to the step's loss sums.
 */
export async function trainInParts(run, built, batch, stores, { parts, step, learningRate, runs = null, stale = new Set() }) {
    const shares = splitBatch(batch, partsOf(batch.size, parts));
    const steps = built.phases
        ? built.phases.flatMap((phase, index) => (runs[index] ? [{ "split": phase.split, "suffix": `:${index}`, "rate": learningRate[index], "positions": phase.positions }] : []))
        : [{ "split": built.split, "suffix": "", "rate": learningRate, "positions": null }];
    const sums = [];
    try {
        for (const { split, suffix, rate, positions } of steps) {
            const own = await splitInParts(run, built, batch, shares, stores, { split, suffix, step, "learningRate": rate, stale });
            (positions ?? own.map((_, position) => position)).forEach((position, at) => {
                sums[position] = own[at];
            });
        }
        return sums;
    } finally {
        shares.forEach((share) => [...share.x, ...share.y, ...share.weights].forEach((tensor) => tensor.dispose()));
    }
}

// One split step (build/split.js: the model's, or a phase's, its steps named with `suffix`) on the
// parts `shares` of `batch`: resolves to its loss sums. `stale`: the suffixes of the steps whose
// sums of gradients a batch that failed midway left (split.inParts), started again first.
async function splitInParts(run, built, batch, shares, stores, { split, suffix, step, learningRate, stale }) {
    const made = [];
    try {
        if (split.inParts && stale.has(suffix)) {
            await run(`reset${suffix}`, {}, stores, undefined, step);
            stale.delete(suffix);
        }
        let divisors = {};
        if (split.divisors) {
            const values = await run("divisors", targetFeeds(batch, built), stores, batch.size, 0);
            made.push(...values);
            divisors = Object.fromEntries(split.divisorInputs.map((input, index) => [input, values[index]]));
        }
        // Every part at once, each drawing random numbers of its own (Dropout). In parts
        // (split.inParts), each adds its gradients, times its size, to sums beside the weights.
        const settled = await Promise.allSettled(shares.map((share, index) => {
            const weight = split.inParts ? new Tensor([share.size], [], { "dtype": "float64" }) : null;
            made.push(...(weight ? [weight] : []));
            return run(`gradients${suffix}`, { ...batchFeeds(share, built), ...divisors, ...(weight ? { [BATCH_WEIGHT]: weight } : {}) }, stores, share.size, step * shares.length + index);
        }));
        settled.forEach((outcome) => made.push(...(outcome.value ?? [])));
        const failed = settled.find((outcome) => outcome.status === "rejected");
        if (failed) {
            throw failed.reason;
        }
        const results = settled.map((outcome) => outcome.value);
        const count = split.losses;
        const sums = new Array(count).fill(0).map((_, position) => results.reduce((sum, fetched) => sum + fetched[position][VALUES][0], 0));
        const changed = split.inParts ? split.assigned : [...split.trained, ...split.assigned];
        const sizes = shares.map((share) => share.size);
        const means = changed.map(({ input }, position) => weightedMean(results.map((fetched) => fetched[count + position]), sizes, built.graph.inputs.get(input).dtype));
        made.push(...means);
        const rate = new Tensor([learningRate], [], { "dtype": "float64" });
        made.push(rate);
        made.push(...await run(`update${suffix}`, { ...Object.fromEntries(changed.map(({ input }, position) => [input, means[position]])), [LEARNING_RATE]: rate }, stores, undefined, step));
        return sums;
    } catch (error) {
        if (split.inParts) {
            stale.add(suffix);
        }
        throw error;
    } finally {
        made.forEach((tensor) => tensor.dispose());
    }
}

// The parts of a batch of `size` samples: their sizes, as equal as can be.
const partsOf = (size, parts) => sharesOf(size, new Array(Math.min(parts, size)).fill(1));

/** An evaluation's step on `batch` in `parts` (as trainInParts()): resolves to its loss sums. */
export async function evaluateInParts(run, name, built, batch, stores, parts) {
    const shares = splitBatch(batch, partsOf(batch.size, parts));
    try {
        const results = await Promise.all(shares.map((share) => run(name, batchFeeds(share, built), stores, share.size, 0)));
        const sums = results[0].map((_, position) => results.reduce((sum, fetched) => sum + fetched[position][VALUES][0], 0));
        results.forEach((fetched) => fetched.forEach((tensor) => tensor.dispose()));
        return sums;
    } finally {
        shares.forEach((share) => [...share.x, ...share.y, ...share.weights].forEach((tensor) => tensor.dispose()));
    }
}

/**
 * A prediction on `tensors` (one per model input, on the host) in `parts`, with `feedsOf(tensors)`
 * its feeds: resolves to its results, each the parts' joined along the batch.
 */
export async function predictInParts(run, name, tensors, feedsOf, parts, step) {
    const shares = splitBatch({ "x": tensors, "y": [], "weights": [] }, partsOf(tensors[0].shape[0], parts));
    try {
        const results = await Promise.all(shares.map((share) => run(name, feedsOf(share.x), share.size, step)));
        return results[0].map((_, position) => {
            const pieces = results.map((fetched) => fetched[position]);
            const values = new pieces[0][VALUES].constructor(pieces.reduce((sum, piece) => sum + piece[VALUES].length, 0));
            pieces.reduce((at, piece) => (values.set(piece[VALUES], at), at + piece[VALUES].length), 0);
            const joined = new Tensor(values, [pieces.reduce((sum, piece) => sum + piece.shape[0], 0), ...pieces[0].shape.slice(1)], { "dtype": pieces[0].dtype });
            pieces.forEach((piece) => piece.dispose());
            return joined;
        });
    } finally {
        shares.forEach((share) => share.x.forEach((tensor) => tensor.dispose()));
    }
}
