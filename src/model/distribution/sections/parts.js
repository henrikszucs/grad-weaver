// How many parts a batch of a model in sections is cut into (`microbatches: "auto"`, step 15 of the
// distribution plan), by the plan's formula: with M parts a step takes about the sum of every
// stage, plus M - 1 times the slowest, where each stage of a part takes its section's share of a
// batch over M and what each part costs there however small (a request's round trip). A function
// of plain numbers.

// The most parts tried.
const MOST = 64;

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
