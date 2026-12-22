// How a batch is divided among the replicas of a model (model/parallel.js): as equal as can be, in
// given proportions, or so that all finish at the same time (balance()), from what a share costs
// on each; or into the groups of equal shares, each replica computing whole ones (equalGroups()).
// Functions of plain numbers.

// The parts a batch is divided into for balanced shares: a step compiled for a share's size serves
// the next batches too, so shares do not follow every change of a measured time.
export const PARTS = 16;

/**
 * The samples of each share when `size` samples are split in proportion to `weights` (numbers of 0
 * or more, not all 0): rounded down, the samples left over to the shares that lost most by it, of
 * equals to the first. A weight of 0 gets none.
 */
export function sharesOf(size, weights) {
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    const exact = weights.map((weight) => size * weight / total);
    const sizes = exact.map(Math.floor);
    const order = weights.map((_, index) => index).filter((index) => weights[index] > 0).sort((a, b) => (exact[b] - sizes[b]) - (exact[a] - sizes[a]) || a - b);
    const left = size - sizes.reduce((sum, count) => sum + count, 0);
    for (let position = 0; position < left; position++) {
        sizes[order[position % order.length]]++;
    }
    return sizes;
}

/**
 * A batch of `size` samples in groups, where each replica computes whole groups, `parts` of them
 * (speed-shares.js): as many groups as parts in all, of the sizes of equal shares (sharesOf()),
 * given to the replicas in order. { groups: [{ replica, size }] in order, sizes: each replica's
 * samples }.
 */
export function equalGroups(size, parts) {
    const sizes = sharesOf(size, parts.flatMap((count) => new Array(count).fill(1)));
    const owners = parts.flatMap((count, replica) => new Array(count).fill(replica));
    return {
        "groups": sizes.map((each, group) => ({ "replica": owners[group], "size": each })),
        "sizes": parts.map((_, replica) => sizes.reduce((sum, each, group) => sum + (owners[group] === replica ? each : 0), 0))
    };
}

/**
 * Shares in fixed proportions, the same in every run: `weights`, one per replica (all equal: shares
 * as equal as can be). The surface of SpeedShares (speed-shares.js).
 */
export class FixedShares {
    #weights;

    constructor(weights) {
        this.#weights = weights;
    }

    // Goes on with the replicas `live` (indices): equal ones where the others had every sample.
    keep(live) {
        const weights = live.map((index) => this.#weights[index]);
        this.#weights = weights.some((weight) => weight > 0) ? weights : weights.map(() => 1);
    }

    next(size) {
        return { "sizes": sharesOf(size, this.#weights), "alone": false };
    }

    record() {}

    report() {
        const total = this.#weights.reduce((sum, weight) => sum + weight, 0);
        return { "shares": this.#weights.map((weight) => weight / total), "costs": null, "measuring": false };
    }
}

/**
 * What a share costs, as { fixed, each } (seconds, and seconds per sample), from measurements
 * [{ size, seconds }]: a line through them where they are of different sizes, else all per sample.
 */
export function costFrom(measurements) {
    const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
    const size = mean(measurements.map((each) => each.size));
    const seconds = mean(measurements.map((each) => each.seconds));
    const spread = measurements.reduce((sum, each) => sum + (each.size - size) ** 2, 0);
    const slope = spread === 0 ? seconds / size : measurements.reduce((sum, each) => sum + (each.size - size) * (each.seconds - seconds), 0) / spread;
    // Noise can tilt the line until it makes no sense: neither part is below 0, nor is a sample free.
    const each = Math.min(Math.max(slope, seconds / size / 100), seconds / size);
    return { "fixed": Math.max(0, seconds - each * size), each };
}

/**
 * The seconds a step takes with the shares `sizes`: the slowest, where all compute at the same
 * time, but those that share the host's thread (`blocks`) one after another.
 */
export function stepTime(costs, sizes) {
    let host = 0;
    let slowest = 0;
    costs.forEach(({ fixed, each, blocks }, index) => {
        const seconds = sizes[index] === 0 ? 0 : fixed + each * sizes[index];
        host += blocks ? seconds : 0;
        slowest = Math.max(slowest, blocks ? host : seconds);
    });
    return slowest;
}

// The sets of replicas that balance() tries: every one of a few; of many, the fastest on a whole
// batch, one more each time, at most one per part (`all` of them).
function setsOf(costs, size, all) {
    const indices = costs.map((_, index) => index);
    if (costs.length <= 8) {
        return Array.from({ "length": 2 ** costs.length - 1 }, (_, set) => indices.filter((index) => (set + 1) & (1 << index)));
    }
    const time = ({ fixed, each }) => fixed + each * size;
    const fastest = indices.sort((a, b) => time(costs[a]) - time(costs[b])).slice(0, all);
    return fastest.map((_, count) => fastest.slice(0, count + 1));
}

/**
 * The best shares of a batch of `size` samples, as `all` parts in all per replica (PARTS; groups,
 * as many as the replicas, in speed-shares.js): [parts]. `costs` are per replica { fixed, each,
 * blocks } (costFrom(); `blocks` as in stepTime()). Every set of replicas (setsOf()) is tried, each
 * filled part by part where the step stays shortest, so a replica that would only slow the others
 * down gets nothing.
 */
export function balance(costs, size, all = PARTS) {
    const part = size / all;
    let best = null;
    for (const members of setsOf(costs, size, all)) {
        const parts = costs.map((_, index) => (members.includes(index) ? 1 : 0));
        const timeOf = (given) => stepTime(costs, given.map((count) => count * part));
        for (let given = members.length; given < all; given++) {
            let least = null;
            for (const index of members) {
                const tried = parts.with(index, parts[index] + 1);
                // Of equals, the one that finishes first.
                const own = costs[index].fixed + costs[index].each * tried[index] * part;
                const time = timeOf(tried);
                if (least === null || time < least.time || (time === least.time && own < least.own)) {
                    least = { index, time, own };
                }
            }
            parts[least.index]++;
        }
        const time = timeOf(parts);
        if (best === null || time < best.time) {
            best = { time, parts };
        }
    }
    return best.parts;
}
