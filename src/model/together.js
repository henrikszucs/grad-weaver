// Runs work on several replicas at the same time, as far as that is possible: what is on a device
// with memory of its own (a GPU, another instance) computes while the host does its own part. Used
// for the shares of a batch (parallel.js) and the stages of a model in sections
// (distribution/sections/).

import { pause } from "./pause.js";

/** Waits for every promise, then throws the first failure, so that nothing runs on after it. */
export async function settle(promises) {
    const outcomes = await Promise.allSettled(promises);
    const failed = outcomes.find((outcome) => outcome.status === "rejected");
    if (failed) {
        throw failed.reason;
    }
}

/** True for a replica whose steps hold the thread from start to end: the host's own. */
export const blocks = (replica) => !replica.onDevice && replica.device.asynchronous !== true;

/**
 * Resolves once the work started on replicas (`started`: [{ replica, run }], its promise) has
 * really left, its messages sent and its commands submitted, so that the host may take the thread.
 */
export async function haveLeft(started) {
    if (started.length > 0) {
        // A run that fails has nothing left to send (its connection may have ended).
        await Promise.all(started.map(({ replica, run }) => Promise.race([replica.sent?.(), run.catch(() => {})])));
        await pause();
    }
}

/**
 * Runs `start(item)` for every item and waits for all of them. Those on a replica (`replicaOf(item)`)
 * that computes elsewhere start first; a step on the host holds the thread, so before the first one
 * the others' work must have left.
 */
export async function runTogether(items, replicaOf, start) {
    const running = [];
    const begin = (item) => {
        const run = start(item);
        // Handled here as well: it may fail while this waits before settle() does.
        run.catch(() => {});
        running.push(run);
        return { "replica": replicaOf(item), run };
    };
    const here = items.filter((item) => blocks(replicaOf(item)));
    const away = items.filter((item) => !here.includes(item)).map(begin);
    if (here.length > 0) {
        await haveLeft(away);
    }
    here.forEach(begin);
    await settle(running);
}
