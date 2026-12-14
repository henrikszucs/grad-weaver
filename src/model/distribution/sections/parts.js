// How many parts a batch of a model in sections is cut into (`microbatches: "auto"`, step 15 of the
// distribution plan), by the plan's formula: with M parts a step takes about the sum of every
// stage, plus M - 1 times the slowest, where each stage of a part takes its section's share of a
// batch over M and what each part costs there however small (a request's round trip). Where the
// model is cut is chosen with M (partitionInParts): the division of the least sum is not the best
// in parts, where the slowest section counts M times. Functions of plain numbers.

import { partition } from "./partition.js";

// The most parts tried.
const MOST = 64;
// The most divisions tried, each with its slowest section faster than the last's.
const DIVISIONS = 32;

/** The seconds of a step in `parts` parts, of `stages`: per section { seconds (of a whole batch), overhead (per part) }. */
export function stepSeconds(stages, parts) {
    const each = stages.map(({ seconds, overhead }) => seconds / parts + overhead);
    return each.reduce((sum, value) => sum + value, 0) + (parts - 1) * Math.max(...each);
}

/** The number of parts, from 1 to a batch of `batch` samples, with the shortest step; the fewest of equals. */
export function chooseParts(stages, batch) {
    let best = { "parts": 1, "seconds": stepSeconds(stages, 1) };
    for (let parts = 2; parts <= Math.min(batch, MOST); parts++) {
        const seconds = stepSeconds(stages, parts);
        if (seconds < best.seconds) {
            best = { parts, seconds };
        }
    }
    return best.parts;
}

/** The stages of a division of partition()'s `layers` and `resources`: per part { seconds, overhead }. */
export function stagesOf(layers, resources, parts) {
    return parts.map(({ resource, from, to }) => {
        const { speed, bandwidth, latency } = resources[resource];
        const work = layers.slice(from, to).reduce((sum, layer) => sum + layer.work, 0);
        const coming = from === 0 ? 0 : layers[from - 1].crossing / bandwidth;
        return { "seconds": work / speed + coming, "overhead": 2 * latency };
    });
}

/**
 * Divides layers among resources (partition()'s arguments) together with the number of parts a
 * batch of `batch` samples is cut into: { parts (partition()'s), microbatches }, or null if no
 * division fits. The divisions tried are those of the least sum for a slowest section under a
 * bound, lowered below the last one's slowest each time: the fastest of each step's time is taken.
 */
export function partitionInParts(layers, resources, batch) {
    let best = null;
    let bound = Infinity;
    for (let tried = 0; tried < DIVISIONS; tried++) {
        const parts = partition(layers, resources, { bound });
        if (parts === null) {
            break;
        }
        const stages = stagesOf(layers, resources, parts);
        const microbatches = chooseParts(stages, batch);
        const seconds = stepSeconds(stages, microbatches);
        if (best === null || seconds < best.seconds) {
            best = { parts, microbatches, seconds };
        }
        const slowest = Math.max(...stages.map((stage) => stage.seconds));
        if (!(slowest > 0)) {
            break;
        }
        bound = slowest * (1 - 1e-9);
    }
    return best && { "parts": best.parts, "microbatches": best.microbatches };
}
