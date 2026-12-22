// Runs one step on the shares of a batch, each on its replica (parallel.js): at the same time where
// they can (together.js), or in turn where their times are measured; a replica's several shares
// (groups, distribution/speed-shares.js) one after another. A share whose replica is lost is
// computed by the primary, where training goes on without it.

import { runStage } from "./distribution/sections/stage.js";
import { runTogether } from "./together.js";

/**
 * Runs the step `name` on every share ([{ index, size, samples }], batch-shares.js) and puts what
 * each gave into `results` (the caller's, to free: per share, per fetch, { host, kept }).
 * - replicas, stores: the model's, and each one's store of the pass
 * - feedsOf(share), randomStepOf(share): what the step is fed, and the step its random numbers
 *   are drawn for
 * - only:   the split step (build/split.js) of the one share, the primary's, whose gradients stay
 *           on its device for the update; else null
 * - inTurn: one share after another
 * - goesOn: whether the primary computes the share of a replica that is lost
 * Resolves to the seconds each share took.
 */
export async function runShares(shares, results, { replicas, stores, name, feedsOf, randomStepOf, only = null, inTurn = false, goesOn = false }) {
    const seconds = shares.map(() => null);
    const run = async (share) => {
        const start = performance.now();
        const feeds = feedsOf(share);
        const randomStep = randomStepOf(share);
        const on = (index) => {
            const replica = replicas[index];
            const variables = stores[index];
            if (only === null) {
                return replica.run(name, { feeds, variables, "samples": share.samples }, randomStep).then((tensors) => tensors.map((tensor) => ({ "host": tensor, "kept": tensor })));
            }
            // With the primary alone, its gradients stay where the update takes them.
            const fetches = only.gradients.fetches.map((_, position) => position < only.losses);
            return runStage(replica, name, { feeds, variables, "batch": share.size, "stays": fetches.map((loss) => !loss), "leaves": fetches, "samples": share.samples }, randomStep);
        };
        const position = shares.indexOf(share);
        results[position] = await on(share.index).catch((error) => {
            if (goesOn && share.index !== 0 && replicas[share.index].device.alive === false) {
                return on(0);
            }
            throw error;
        });
        seconds[position] = (performance.now() - start) / 1000;
    };
    if (inTurn) {
        for (const share of shares) {
            await run(share);
        }
    } else {
        await runTogether(byReplica(shares), ([first]) => replicas[first.index], async (own) => {
            for (const share of own) {
                await run(share);
            }
        });
    }
    return seconds;
}

// The shares of each replica, in their order: [[share, ...], ...] by first appearance.
function byReplica(shares) {
    const lists = new Map();
    for (const share of shares) {
        lists.set(share.index, [...lists.get(share.index) ?? [], share]);
    }
    return [...lists.values()];
}
