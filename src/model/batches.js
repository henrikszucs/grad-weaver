// The batches of a pass over a dataset (runner.js), one of them asked for ahead where a step waits
// for a device of its own (a GPU): the host loads and stacks the next batch while the device
// computes this one, instead of after it. On "js" a step computes on the thread that loads, so
// nothing would overlap, and batches are asked for when they are due.

/**
 * Wraps a dataset's iterator of batches (dataset[BATCHES]), each batch placed for the steps by
 * `place(batch)` (places.js), which resolves to it.
 * - next():  resolves to the next batch, or null at the end of the pass
 * - ahead(): asks for the batch after this one now, if `early` (once a step has started)
 * - close(): frees a batch that was asked for and is not used, and ends the iterator
 */
export function batchesOf(iterator, early, place = async (batch) => batch) {
    let asked = null;
    const ask = () => {
        const promise = iterator.next().then(async (result) => (result.done ? result : { "done": false, "value": await place(result.value) }));
        // Handled at once, so that a loader failing while a step runs is no unhandled rejection;
        // next() throws its error when its batch is due.
        promise.catch(() => {});
        return promise;
    };
    return {
        async next() {
            const promise = asked ?? ask();
            asked = null;
            const { value, done } = await promise;
            return done ? null : value;
        },
        ahead() {
            if (early && asked === null) {
                asked = ask();
            }
        },
        async close() {
            if (asked !== null) {
                // The pass ends early (it was stopped, or failed): the error that ended it is
                // the one to report, not this batch's.
                const result = await asked.catch(() => null);
                asked = null;
                if (result !== null && !result.done) {
                    result.value.dispose();
                }
            }
            await iterator.return();
        }
    };
}
