// The search of gw.precision.suggest() (see "Searching" in
// docs/plans/done/2026-12-01-precision-optimization.md), apart from what it measures: each candidate
// alone in each of its dtypes, the heaviest first, until a group of dtypes of one weight all cost
// more than the budget (a lighter one would cost more still); then narrowing greedily from the
// model as it is: the step (one candidate to its next lighter dtype that fits the budget alone)
// that saves the most bytes per unit of cost, kept if the plan with it still fits the budget.

/**
 * - candidates: [{ dtype, dtypes (the heaviest first), bytes(dtype) }]
 * - cost(choice): resolves to how much worse the goal's measure is with `choice` (a Map from
 *   a candidate's index to its dtype; the others keep theirs) than with none
 * - budget:       the cost that may not be exceeded (Infinity for none)
 * - weigh(choice): the bytes of the plan of a choice
 * - maxBytes:     stop once the plan weighs at most this (null: go on while steps fit)
 * Resolves to { choice, costs (per candidate, dtype -> its cost alone), steps (the steps kept,
 * in order: [index, dtype, previous dtype or undefined]) }.
 */
export async function search({ candidates, cost, budget, weigh, maxBytes }) {
    const costs = candidates.map(() => new Map());
    for (const [index, candidate] of candidates.entries()) {
        for (let start = 0; start < candidate.dtypes.length;) {
            const bytes = candidate.bytes(candidate.dtypes[start]);
            const group = candidate.dtypes.filter((dtype) => candidate.bytes(dtype) === bytes);
            let fitting = false;
            for (const dtype of group) {
                const alone = await cost(new Map([[index, dtype]]));
                costs[index].set(dtype, alone);
                fitting ||= alone <= budget;
            }
            start += group.length;
            if (!fitting) {
                break;
            }
        }
    }

    // Costs much smaller than the budget count as this, so that saving bytes decides.
    const least = Number.isFinite(budget) ? Math.max(budget, Number.MIN_VALUE) * 1e-6 : 1e-12;
    let choice = new Map();
    // Candidates whose next step costs too much with the others.
    const blocked = new Set();
    const steps = [];
    while (maxBytes === null || weigh(choice) > maxBytes) {
        let best = null;
        for (const [index, candidate] of candidates.entries()) {
            const now = choice.get(index) ?? candidate.dtype;
            const nowCost = choice.has(index) ? costs[index].get(now) : 0;
            const lighter = candidate.dtypes.filter((dtype) => candidate.bytes(dtype) < candidate.bytes(now) && costs[index].get(dtype) <= budget);
            if (blocked.has(index) || lighter.length === 0) {
                continue;
            }
            // The next lighter dtypes; of those, the one that costs least alone.
            const next = lighter.filter((dtype) => candidate.bytes(dtype) === candidate.bytes(lighter[0]))
                .reduce((a, b) => (costs[index].get(b) < costs[index].get(a) ? b : a));
            const score = (candidate.bytes(now) - candidate.bytes(next)) / (Math.max(costs[index].get(next) - nowCost, 0) + least);
            if (best === null || score > best.score) {
                best = { index, next, score };
            }
        }
        if (best === null) {
            break;
        }
        const trial = new Map(choice).set(best.index, best.next);
        if (await cost(trial) <= budget) {
            steps.push([best.index, best.next, choice.get(best.index)]);
            choice = trial;
        } else {
            blocked.add(best.index);
        }
    }
    return { choice, costs, steps };
}
