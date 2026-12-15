// Starts a model's steps for its runner (runner.js): a step of a pass on a batch, and a prediction
// on tensors. Both name data that does not fit by the model's inputs and targets.

import { checkFeeds } from "../core/runtime/step.js";
import { batchFeeds, describeFeedError, objectiveWeightFeeds } from "./feeds.js";
import { completeSums, phasePlan } from "./phase-cycle.js";
import { placeTensors } from "./places.js";

/**
 * Starts the step `name` on a batch, and takes the batch: { losses, size, failed } for runPass(),
 * the batch freed once the step has run. `counters` are the runner's: a training step is counted
 * when it starts, so that the next one, which may start before its losses are read, has the next
 * learning rate and random numbers; a step that fails gives its count back.
 */
export function startStep(name, batch, { built, sharing, stores, counters, training }) {
    let running;
    let learningRate = null;
    // Of a model with phases, a training step is fed its objectives' weights as they are now.
    const fed = training ? objectiveWeightFeeds(built) : {};
    const free = () => [...Object.values(fed), batch].forEach((each) => each.dispose());
    try {
        batch.fed = fed;
        // Data that does not fit fails here, as the step starts, not later when it runs: on a
        // device, a pass starts the next step without waiting for this one, and must not.
        checkFeeds(built.graph, batchFeeds(batch, built));
        // With gradient accumulation, the batches of a group share an update, and its rate; the
        // last of them runs it.
        const every = training ? built.accumulation : 1;
        let plan = { "apply": every > 1 && (counters.step + 1) % every === 0 };
        if (training && built.phases) {
            // Of a model with phases: per phase its rate, whether it runs on this batch, and
            // whether its group ends (phase-cycle.js).
            plan = phasePlan(built, counters);
            ({ learningRate } = plan);
        } else if (training) {
            learningRate = built.optimizer.learningRateAt(Math.floor(counters.step / every)) * counters.rateScale;
        }
        running = sharing.step(name, batch, stores, { "step": counters.step, learningRate, ...plan });
        if (training && built.cycle > 1) {
            running = running.then((sums) => completeSums(built, sums, batch.size));
        }
    } catch (error) {
        free();
        throw describeFeedError(error);
    }
    if (training) {
        counters.step++;
        counters.lastBatch = batch.size;
        counters.learningRate = Array.isArray(learningRate) ? learningRate[0] : learningRate;
    }
    const started = { "size": batch.size, "failed": false };
    started.losses = running.catch((error) => {
        started.failed = true;
        if (training) {
            counters.step--;
        }
        throw describeFeedError(error);
    }).finally(free);
    // Handled here as well, so that a step failing while the next one starts is no unhandled
    // rejection: the pass throws its error where it reads its losses.
    started.losses.catch(() => {});
    return started;
}

/**
 * Runs the prediction step `name` on one tensor per model input (or null): on a replica, or with null
 * through the sections (`sharing`). Resolves to one tensor per output. `variables`: the store
 * the step reads (default: the replica's), or `stores`, the sections' (for the weights' averages).
 */
export async function predictOn(replica, name, inputs, { built, sharing, counters, variables = replica?.variables, stores = undefined }) {
    // An input the outputs do not depend on may be null (predict-inputs.js): it is not fed.
    const given = inputs.flatMap((tensor, index) => (tensor === null ? [] : [index]));
    const placed = await placeTensors(given.map((index) => inputs[index]), replica ?? { "device": {} });
    const feeds = Object.fromEntries(given.map((index, at) => [built.inputNames[index], placed.tensors[at]]));
    try {
        if (replica === null) {
            return await sharing.predict(name, feeds, counters.step, stores);
        }
        return await replica.run(name, { feeds, variables, "keep": placed.keep }, counters.step);
    } catch (error) {
        throw describeFeedError(error);
    } finally {
        placed.dispose();
    }
}
