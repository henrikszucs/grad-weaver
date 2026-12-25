// A pass over a dataset whose steps do not depend on each other, an evaluation on replicas
// (balanced.js): several batches are on their way at the same time, each a job for a replica that
// is free. The surface of runPass() (model/pass.js), whose steps follow one another.

import { batchesOf } from "../batches.js";

/**
 * Runs an evaluation. Resolves to { losses, metrics } (means over all samples), or null if it was
 * stopped before all its steps had started. `width` is how many batches may be on their way; the
 * other options are runPass()'s.
 */
export async function runJobs(iterator, { width, sumCount, means, place, start, metrics, stopped, onBatchEnd, callback }) {
    const batches = batchesOf(iterator, true, place);
    const sums = new Array(sumCount).fill(0);
    let samples = 0;
    const running = new Set();
    let failure = null;
    // The callbacks after batches, one after another in the order the batches end in.
    let told = Promise.resolve();
    let ended = 0;
    try {
        for (let batch = await batches.next(); batch !== null; batch = await batches.next()) {
            if (stopped()) {
                batch.dispose();
                return null;
            }
            const step = start(batch);
            const job = step.losses.then((losses) => {
                losses.forEach((sum, position) => {
                    sums[position] += sum;
                });
                samples += step.size;
                if (onBatchEnd) {
                    told = told.then(async () => callback(onBatchEnd, ended++, { "losses": means(losses, step.size), "metrics": await metrics() }));
                    return told;
                }
                return undefined;
            }).catch((error) => {
                failure ??= { error };
            }).finally(() => running.delete(job));
            running.add(job);
            batches.ahead();
            if (running.size >= width) {
                await Promise.race(running);
            }
            if (failure !== null) {
                throw failure.error;
            }
        }
        await Promise.all(running);
        if (failure !== null) {
            throw failure.error;
        }
        if (samples === 0) {
            throw new Error("The dataset produced no batches. Add data definitions with dataset.add(), and check \"dropRemainder\".");
        }
        return { "losses": means(sums, samples), "metrics": await metrics() };
    } finally {
        await Promise.all(running);
        await batches.close();
    }
}
