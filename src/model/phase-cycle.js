// The cycle of a model's phases (build/phases.js) where a phase has `every`: a cycle is as many
// batches as the largest `every`, and a phase runs on the last `every` batches of it, so that the
// phase with fewer runs acts after the others' further updates (a critic updated n times on n
// batches, then the generator once, on the n-th). The place in the cycle is the count of training
// steps, which a checkpoint keeps. Here: which phases run on a batch, each one's learning rate and
// accumulated update by its own count of runs, and the sums of a step whose phases did not all run.

// Whether a phase runs on the batch of training step `step`, and how often it ran before it.
const runsAt = (every, cycle, step) => step % cycle >= cycle - every;
const runsBefore = (every, cycle, step) => Math.floor(step / cycle) * every + Math.max(0, (step % cycle) - (cycle - every));

/**
 * What the phases of `built` do on the batch of a training step (`counters`: the runner's `step`
 * and `rateScale`): { learningRate, runs, apply }, each one entry per phase: its optimizer's rate
 * at the updates it has made (a schedule counts a phase's own updates), whether it runs, and
 * whether its accumulated gradients are applied after it (the last batch of a group of its own).
 */
export function phasePlan(built, { step, rateScale }) {
    const { phases, cycle, accumulation } = built;
    const before = phases.map((phase) => runsBefore(phase.every, cycle, step));
    const runs = phases.map((phase) => runsAt(phase.every, cycle, step));
    return {
        "learningRate": phases.map((phase, index) => phase.optimizer.learningRateAt(Math.floor(before[index] / accumulation)) * rateScale),
        runs,
        "apply": phases.map((_, index) => runs[index] && accumulation > 1 && (before[index] + 1) % accumulation === 0)
    };
}

// Replica -> the batches it has trained on alone.
const trained = new WeakMap();

/**
 * Which phases run on the next batch of a replica that trains alone, in rounds (distribution/
 * rounds.js): each replica keeps a place of its own in the cycle, by the batches it was given, so
 * that every one runs every phase. Null where no phase has `every`: all run.
 */
export function ownRuns(built, replica) {
    if (built.cycle === 1) {
        return null;
    }
    const step = trained.get(replica) ?? 0;
    trained.set(replica, step + 1);
    return built.phases.map((phase) => runsAt(phase.every, built.cycle, step));
}

/**
 * The sums of a training step on `size` samples whose phases did not all run (`sums`, with holes
 * for those), as a pass adds them up: 0 for a phase that did not run, and, where the model counts
 * them (`built.trainingSums`, finish.js), the samples each phase ran on, which its losses' means
 * of an epoch are taken over.
 */
export function completeSums(built, sums, size) {
    built.phases.forEach((phase, index) => {
        const ran = sums[phase.positions[0]] !== undefined;
        if (!ran) {
            phase.positions.forEach((position) => {
                sums[position] = 0;
            });
        }
        if (built.trainingSums !== null) {
            sums[built.evaluate.fetches.length + index] = ran ? size : 0;
        }
    });
    return sums;
}
