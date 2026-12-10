// One pass over a dataset (runner.js): an epoch of training, or an evaluation. The runner starts
// a step on each batch (batches.js loads the next one meanwhile, on a GPU), and the pass adds up
// the steps' losses. On a device with memory of its own, and without a callback after every
// batch, steps follow each other without waiting: a step's losses are read back while the next
// step runs, so that the device has the next step's work before it finishes this one.

import { batchesOf } from "./batches.js";
import { pause } from "./pause.js";

// When a pass last gave timers and rendering a chance to run (pause()). Training steps are
// synchronous on the "js" backend, so without this a long fit() would block the thread it runs on
// from start to end. (On a GPU, each step waits for the device anyway.)
let lastPause = 0;

/**
 * Runs a pass. Resolves to { losses, metrics } (means over all samples), or null if it was
 * stopped before all its steps had run.
 * - iterator:     the batches of the pass (dataset[BATCHES])
 * - sumCount:     the sums a step gives for its losses (finishModel() in build/finish.js)
 * - means(sums, samples): the mean losses of those sums over so many samples
 * - ahead:        true where the next batch is loaded while a step runs: a device with memory of
 *                 its own computes, or another instance
 * - overlap:      true where a step may start before the losses of the one before are read: on
 *                 one resource with memory of its own
 * - place(batch): resolves to a batch as the steps take it (placeBatch() in places.js)
 * - start(batch): starts a step on a batch and takes the batch: { losses, size, failed }, where
 *                 `losses` resolves to the step's sums once it has run, and `failed` is true
 *                 once it has failed
 * - metrics():    resolves to the metrics of the pass so far
 * - stopped, onBatchEnd, callback: see Runner.pass()
 */
export async function runPass(iterator, { sumCount, means, ahead, overlap, place, start, metrics, stopped, onBatchEnd, callback }) {
    const batches = batchesOf(iterator, ahead, place);
    // A callback after a batch is given its losses and the metrics so far, and sees the model as
    // that batch left it, so then every step waits for its results.
    const overlapping = overlap && !onBatchEnd;
    const sums = new Array(sumCount).fill(0);
    let samples = 0;
    // The step whose losses are still to be read, while the next one runs.
    let pending = null;
    const count = async (step) => {
        const losses = await step.losses;
        losses.forEach((sum, position) => {
            sums[position] += sum;
        });
        samples += step.size;
        return losses;
    };
    try {
        for (let index = 0; ; index++) {
            // A step that failed before the next one starts (its data, say) stops the pass there.
            if (pending?.failed) {
                await count(pending);
            }
            const batch = await batches.next();
            if (batch === null) {
                break;
            }
            // Checked before every step, also the first: a signal that is aborted already
            // must not train. A pass whose steps have all run is complete.
            if (stopped()) {
                batch.dispose();
                return null;
            }
            const step = start(batch);
            batches.ahead();
            if (overlapping) {
                const before = pending;
                pending = step;
                if (before !== null) {
                    await count(before);
                }
            } else {
                const losses = await count(step);
                if (onBatchEnd) {
                    await callback(onBatchEnd, index, { "losses": means(losses, step.size), "metrics": await metrics() });
                }
            }
            // Give control back to the event loop now and then.
            if (Date.now() - lastPause > 16) {
                await pause();
                lastPause = Date.now();
            }
        }
        if (pending !== null) {
            const last = pending;
            pending = null;
            await count(last);
        }
        if (samples === 0) {
            throw new Error("The dataset produced no batches. Add data definitions with dataset.add(), and check \"dropRemainder\".");
        }
        return { "losses": means(sums, samples), "metrics": await metrics() };
    } finally {
        // A step still running when the pass ends early is waited for; its losses do not count.
        await pending?.losses.catch(() => {});
        await batches.close();
    }
}
