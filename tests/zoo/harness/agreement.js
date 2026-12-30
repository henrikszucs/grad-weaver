// The zoo's yardstick (the plan's decision 3): a value of GradWeaver's agrees with PyTorch's where
// its distance from PyTorch's float64 value on the CPU is within FACTOR times PyTorch's own
// distance from it in the same arithmetic (the largest of its other runs in that precision:
// float64 on CUDA; float32 on its CPU and on CUDA; bfloat16 under autocast), or within FLOOR. So no
// tolerance is chosen per model, and a layer defined otherwise than PyTorch's fails by orders of
// magnitude. Each check gives rows { what, ours, pytorch, passes } for the test's diagnostics.

/** How many times PyTorch's own distance from float64 ours may be. */
export const FACTOR = 10;

/** The distance that passes whatever PyTorch's is: a few roundings of float32. */
export const FLOOR = 1e-6;

/**
 * PyTorch's own distance from which a value is rounding alone, and passes: its float64 value is
 * nearly zero, as the change of a weight without a gradient in exact arithmetic (the key bias of
 * softmax attention, which adds the same to all of a query's scores), so that every other run's
 * value is all rounding, PyTorch's too, and comparing ours says nothing.
 */
export const NOISE = 1;

/** The largest difference of `values` from `reference`, relative to the largest of `reference`. */
export function largestDifference(values, reference) {
    let largest = 0;
    let difference = 0;
    for (let index = 0; index < reference.length; index++) {
        largest = Math.max(largest, Math.abs(reference[index]));
        difference = Math.max(difference, Math.abs(values[index] - reference[index]));
    }
    return largest === 0 ? difference : difference / largest;
}

/** The norm of the difference of `values` from `reference`, relative to the norm of `reference`. */
export function normDifference(values, reference) {
    let norm = 0;
    let difference = 0;
    for (let index = 0; index < reference.length; index++) {
        norm += reference[index] ** 2;
        difference += (values[index] - reference[index]) ** 2;
    }
    return Math.sqrt(norm === 0 ? difference : difference / norm);
}

/**
 * A value of ours against `reference`, PyTorch's own distance the largest of `yardsticks`'; one
 * that is rounding alone (from NOISE) says so in `noise`.
 */
export function against(what, ours, reference, yardsticks, measure) {
    const distance = measure(ours, reference);
    const pytorch = Math.max(0, ...yardsticks.map((values) => measure(values, reference)));
    const noise = pytorch >= NOISE;
    return { what, "ours": distance, pytorch, noise, "passes": noise || distance <= Math.max(FACTOR * pytorch, FLOOR) };
}

/**
 * A run's losses, step by step: each against the largest of PyTorch's distances up to that step,
 * since a run's losses part more as it goes, and at least `start` (PyTorch's distance in a loss
 * before any training, as the first steps are: one step's is a sample too few).
 */
export function lossesAgainst(what, ours, reference, yardsticks, start = 0) {
    const relative = (value, step) => Math.abs(value - reference[step]) / Math.max(Math.abs(reference[step]), Number.MIN_VALUE);
    let envelope = start;
    return ours.map((loss, step) => {
        envelope = Math.max(envelope, ...yardsticks.map((losses) => relative(losses[step], step)));
        const distance = relative(loss, step);
        return { "what": `${what}, step ${step + 1}`, "ours": distance, "pytorch": envelope, "passes": distance <= Math.max(FACTOR * envelope, FLOOR) };
    });
}

/**
 * The tokens a language model writes after a prompt, taking the best each time (`written`),
 * against the reference's (`reference.written`): they agree where they are the same, or where they
 * part at a near-tie, a token whose best two scores along the reference's text
 * (`reference.decoded`, a row per token) are nearer than FACTOR times PyTorch's own largest
 * difference in a score along it (its runs' `decoded`): there, another arithmetic may take the
 * other, and texts written in bfloat16 part from float64's within a few tokens, PyTorch's too. The
 * row's distances are the shares of the tokens not written as the reference's, from the first that
 * differs: ours, and the largest of PyTorch's runs'.
 */
export function writtenAgainst(what, written, reference, yardsticks) {
    const parted = (tokens) => reference.written.findIndex((token, index) => tokens[index] !== token);
    const unwritten = (tokens) => (parted(tokens) === -1 ? 0 : (reference.written.length - parted(tokens)) / reference.written.length);
    const at = parted(written);
    let passes = at === -1;
    if (!passes) {
        const size = reference.decoded.length / reference.written.length;
        const [best, second] = [...reference.decoded.subarray(at * size, (at + 1) * size)].sort((a, b) => b - a);
        const error = Math.max(0, ...yardsticks.map(({ decoded }) => decoded.reduce((most, value, index) => Math.max(most, Math.abs(value - reference.decoded[index])), 0)));
        passes = best - second <= FACTOR * error;
    }
    return { what, "ours": unwritten(written), "pytorch": Math.max(0, ...yardsticks.map(({ "written": tokens }) => unwritten(tokens))), passes };
}

/**
 * The tokens of a beam search (`searched`) against the reference's (`reference.searched`), each
 * without its stop token: they agree where they are the same, or where they can part at a near-tie
 * of the reference's search (`reference.trace`, python/beams.py): a decision whose margin is within
 * FACTOR times PyTorch's own largest difference in a sum of log-probabilities along the reference's
 * finished candidates (its runs' `searchedAlong`). A search in another arithmetic makes the
 * reference's decisions up to its first near-tie, and up to then the best it ends with is one of
 * the reference's running beams or finished candidates after each step: so a near-tie must come no
 * later than the step after the last at which `searched` is one of them (the final choice counted
 * as a step after the last). The row's distances are the shares of the tokens not written as the
 * reference's, from the first that differs: ours, and the largest of PyTorch's runs'.
 */
export function searchedAgainst(what, searched, reference, yardsticks) {
    const best = reference.searched;
    const same = (tokens, others) => tokens.length === others.length && tokens.every((token, index) => token === others[index]);
    const unwritten = (tokens) => {
        const at = best.findIndex((token, index) => tokens[index] !== token);
        const parted = at === -1 && tokens.length > best.length ? best.length : at;
        const most = Math.max(best.length, tokens.length, 1);
        return parted === -1 ? 0 : (most - parted) / most;
    };
    let passes = same(searched, best);
    if (!passes) {
        const differences = (along) => along.flatMap((sums, candidate) => sums.map((sum, step) => Math.abs(sum - reference.searchedAlong[candidate][step])));
        const error = Math.max(0, ...yardsticks.flatMap(({ searchedAlong }) => differences(searchedAlong)));
        const { running, finished, closeness, final } = reference.trace;
        const last = running.findLastIndex((beams, step) => beams.some((beam) => same(beam, searched.slice(0, beam.length))) || finished[step].some((candidate) => same(candidate, searched)));
        passes = [...closeness, final].slice(0, last + 2).some((margin) => margin !== null && margin <= FACTOR * error);
    }
    return { what, "ours": unwritten(searched), "pytorch": Math.max(0, ...yardsticks.map(({ "searched": tokens }) => unwritten(tokens))), passes };
}

// A row as a line: what, our distance, PyTorch's, and how many times it ours is.
const lineOf = ({ what, ours, pytorch }) => `${what}: ${ours.toExponential(2)} (PyTorch's ${pytorch.toExponential(2)}, ${pytorch === 0 ? "-" : (ours / pytorch).toFixed(2)} times)`;

/**
 * The rows' summary: the worst of each kind (the text before its first comma), as lines; and a
 * line for those that are rounding alone.
 */
export function summaryOf(rows) {
    const worst = new Map();
    const noise = rows.filter((row) => row.noise);
    for (const row of rows.filter((each) => !each.noise)) {
        const kind = row.what.split(",")[0];
        const ratio = row.ours / Math.max(row.pytorch, FLOOR / FACTOR);
        if (!worst.has(kind) || ratio > worst.get(kind).ratio) {
            worst.set(kind, { row, ratio });
        }
    }
    const lines = [...worst.values()].map(({ row }) => lineOf(row));
    if (noise.length > 0) {
        lines.push(`${noise.length} rounding alone, PyTorch's own distance ${NOISE} or more: ${noise.slice(0, 3).map(({ what }) => what.split(", ").pop()).join(", ")}${noise.length > 3 ? ", ..." : ""}`);
    }
    return lines;
}

/**
 * The rows with `known` cases applied: each { what (a RegExp of rows), factor, reason }, a case
 * recorded in the zoo's plan, whose rows pass within `factor` times PyTorch's distance in place of
 * FACTOR; a row it lets pass says so in `known`.
 */
export function withKnown(rows, known) {
    return rows.map((row) => {
        const found = row.passes ? undefined : known.find(({ what }) => what.test(row.what));
        return found && row.ours <= found.factor * row.pytorch ? { ...row, "passes": true, "known": found.reason } : row;
    });
}

/** Fails, naming the rows that do not pass (the worst first, at most ten). */
export function requireAgreement(rows, label) {
    const failed = rows.filter(({ passes }) => !passes).sort((a, b) => b.ours / Math.max(b.pytorch, FLOOR) - a.ours / Math.max(a.pytorch, FLOOR));
    if (failed.length > 0) {
        const lines = failed.slice(0, 10).map(lineOf);
        throw new Error(`${label}: ${failed.length} of ${rows.length} values are further from PyTorch's float64 than ${FACTOR} times PyTorch's own:\n    ${lines.join("\n    ")}`);
    }
}
