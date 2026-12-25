// One pass of a model over a dataset, for its runner (runner.js): an epoch of training, or an
// evaluation. Its batches are placed, its steps started on the model's resources, and its loss
// sums and metrics gathered by pass.js (one step after another) or distribution/jobs.js (batches
// to whichever replica is free).

import { BATCHES } from "../data/dataset.js";
import { averagedStores } from "./averages.js";
import { AGAIN } from "./distribution/balanced.js";
import { runJobs } from "./distribution/jobs.js";
import { meanLosses, valuesOf, weighBatch } from "./feeds.js";
import { runPass } from "./pass.js";
import { cacheTarget, placeBatch } from "./places.js";
import { startStep } from "./steps.js";

// The value of every metric now, from the accumulators of a pass (`stores`, one per resource).
async function metricsOf(built, sharing, stores) {
    if (built.metricResults.length === 0) {
        return [];
    }
    return valuesOf(await sharing.metrics(stores));
}

/**
 * One pass over a dataset. Resolves to { losses, metrics } (means over all samples), null if it
 * was stopped before all its steps had run, or AGAIN where an evaluation lost a resource with the
 * metrics it had counted, or a pass its moved primary (the runner starts it again without it).
 * - model:      the runner's { built, sharing, replicas, counters, parts }, and enter(training) and
 *               leave(training), which it calls around the pass
 * - training:   true for an epoch of training
 * - evaluation: the name of the step of an evaluation (default: with the declared weights)
 * - averaged:   of an evaluation with the weights' averages, what it reads (averagedNames())
 * - stopped():  true if the pass is to stop before its next step
 * - onBatchEnd: a callback of the user's after every batch, which the pass runs as
 *               callback(onBatchEnd, index, logs): through the call queue, so that calls made from
 *               it run at once (see CallQueue.callback())
 */
export async function passOver(model, dataset, { training = false, evaluation = "evaluate", averaged = null, stopped, onBatchEnd, callback }) {
    const { built, sharing, replicas, counters, parts } = model;
    // On several resources, the training step is split (build/split.js): its gradient step.
    const step = training ? (built.split || built.phases?.[0].split ? "gradients" : "train") : evaluation;
    if (stopped()) {
        return null;
    }
    // Batches that do not wait for each other: an evaluation's on replicas, training in rounds.
    const jobs = training ? sharing.trainingJobs : sharing.jobs;
    // Metrics describe one pass, so every pass counts them in accumulators of its own, which
    // start from zero, on every resource. Passes can overlap: an evaluation started from a
    // callback of fit() and not awaited goes on while training does.
    const stores = [];
    let read = null;
    model.enter(training);
    try {
        // A primary that is to move moves now, between passes (distribution/balanced.js).
        if (training) {
            await sharing.beforePass?.();
        }
        const { metricVariables } = built;
        // In sections, each section counts the metrics it owns.
        const ownOf = (index) => (sharing.ownerOf ? metricVariables.filter((name) => sharing.ownerOf(name) === index) : metricVariables);
        if (averaged !== null) {
            // An evaluation with the weights' averages reads them in the weights' place (averages.js).
            read = await averagedStores(model, averaged, { ownOf });
            stores.push(...read.stores);
        } else {
            replicas.forEach((replica, index) => stores.push(replica.variables.withOwn(ownOf(index))));
        }
        // A batch stays on the GPU of a model on one resource; on several, it is split on the
        // host, and a step waits for all of them, and the update, anyway.
        const keeper = sharing.batchesOn;
        // The epoch number continues over calls of fit(), so that a shuffled dataset comes in a
        // new order every epoch, not in the same orders for every call.
        const pass = (jobs === undefined ? runPass : runJobs)(dataset[BATCHES](training ? counters.epoch : 0, cacheTarget(keeper)), {
            "sumCount": training ? (built.trainingSums ?? built.split?.losses ?? built.train?.fetches.length ?? built.evaluate.fetches.length) : built.evaluate.fetches.length,
            "width": jobs,
            "ahead": replicas.some((replica) => replica.onDevice),
            "overlap": keeper !== null,
            "means": (sums, samples) => meanLosses(sums, samples, training ? built.trainingDivisors : built.lossDivisors),
            "place": async (batch) => weighBatch(await placeBatch(batch, keeper?.device ?? null), built.sampleWeight),
            "start": (batch) => startStep(step, batch, { ...parts, stores, training }),
            "metrics": () => metricsOf(built, sharing, stores),
            stopped,
            onBatchEnd,
            callback
        });
        // After training, also where it was stopped or failed: a round left open would leave the
        // replicas with weights of their own (rounds.js), and the next call would answer from any.
        const result = await pass.catch(async (error) => {
            await (training ? sharing.afterPass?.(training) : null)?.catch(() => {});
            throw error;
        });
        if (training) {
            await sharing.afterPass?.(training);
        }
        return result;
    } catch (error) {
        if (error !== AGAIN) {
            throw error;
        }
    } finally {
        model.leave(training);
        // The pass's own accumulators (also if a replica could not make its): device memory on a GPU.
        (read ?? { "dispose": () => stores.forEach((store) => store.dispose()) }).dispose();
    }
    return AGAIN;
}
