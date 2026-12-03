// One pass over a dataset (runner.js): an epoch of training, or an evaluation. The runner starts
// a step on each batch (batches.js loads the next one meanwhile, on a GPU), and the pass adds up
// the steps' losses. On a device with memory of its own, and without a callback after every
// batch, steps follow each other without waiting: a step's losses are read back while the next
// step runs, so that the device has the next step's work before it finishes this one.

import { batchesOf } from "./batches.js";

// Gives timers and rendering a chance to run. Training steps are synchronous on the "js"
// backend, so without this a long fit() would block the thread it runs on from start to end.
// (On a GPU, each step waits for the device anyway.)
const pause = typeof setImmediate === "function"
    ? () => new Promise((resolve) => setImmediate(resolve))
    : () => new Promise((resolve) => setTimeout(resolve, 0));
let lastPause = 0;

/**
 * Runs a pass. Resolves to { losses, metrics } (means over all samples), or null if it was
 * stopped before all its steps had run.
 * - iterator:     the batches of the pass (dataset[BATCHES])
 * - lossCount:    the losses a step gives
 * - device:       true where steps run on a device with memory of its own
 * - place(batch): resolves to a batch as the steps take it (placeBatch() in places.js)
 * - start(batch): starts a step on a batch and takes the batch: { losses, size, failed }, where
 *                 `losses` resolves to the step's losses once it has run, and `failed` is true
 *                 once it has failed
 * - metrics():    resolves to the metrics of the pass so far
 * - stopped, onBatchEnd, callback: see Runner.pass()
 */
export async function runPass(iterator, { lossCount, device, place, start, metrics, stopped, onBatchEnd, callback }) {
    const batches = batchesOf(iterator, device, place);
    // A callback after a batch is given its losses and the metrics so far, and sees the model as
    // that batch left it, so then every step waits for its results.
    const overlap = device && !onBatchEnd;
    const sums = new Array(lossCount).fill(0);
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
            if (overlap) {
                const before = pending;
                pending = step;
                if (before !== null) {
                    await count(before);
                }
            } else {
                const losses = await count(step);
                if (onBatchEnd) {
                    await callback(onBatchEnd, index, { "losses": losses.map((sum) => sum / step.size), "metrics": await metrics() });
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
        return { "losses": sums.map((sum) => sum / samples), "metrics": await metrics() };
    } finally {
        // A step still running when the pass ends early is waited for; its losses do not count.
        await pending?.losses.catch(() => {});
        await batches.close();
    }
}
