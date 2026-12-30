// A model's training counters (runner.js): `step` and `epoch`, of training so far (a schedule's
// step and the random numbers of a training pass; a shuffled dataset's epoch, over all calls of
// fit()); `rateScale`, the learning rate's factor (monitor.js); `lastBatch` and `learningRate`, of
// the last training step, for plan() and fit()'s logs. A checkpoint saves step, epoch and
// rateScale. And a training step counted outside fit(): a Computation's run that updates the
// model (ops/eager/update.js; docs/plans/done/2026-12-30-training-loops-over-models.md).

/** The counters, from those that a loaded model's file held (`training`), or from the start. */
export function newCounters(training) {
    const { step = 0, epoch = 0, rateScale = 1 } = training ?? {};
    return { step, epoch, rateScale, "lastBatch": 1, "learningRate": null };
}

/**
 * Counts one training step of `optimizer` that runs outside fit(), as fit() counts a batch
 * (steps.js): { step, learningRate, undo() }, the count it runs at, which its training passes draw
 * their random numbers by, and its learning rate, the schedule's at that count times the factor;
 * undo() takes the step back, where the run fails.
 */
export function countStep(counters, optimizer) {
    const { step } = counters;
    const learningRate = optimizer.learningRateAt(step) * counters.rateScale;
    counters.step++;
    counters.learningRate = learningRate;
    return {
        step,
        learningRate,
        "undo": () => {
            counters.step--;
        }
    };
}
