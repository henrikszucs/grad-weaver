// Runs one stage of a model in sections on its replica. What it gives is needed in two places: by
// later stages of the same section, for which it stays where it was computed (on the GPU, on the
// other instance), and by other sections and as the step's results, for which it comes to the host.

/**
 * Runs the stage `name` on a local replica (or what has its `onDevice` and `run()`).
 * - feeds:     input name -> a tensor, or what an earlier stage kept there
 * - variables: the replica's store of the pass
 * - batch:     the batch size, or undefined for a step on no batch
 * - stays, leaves: per result, whether a later stage here needs it, and whether the host does
 * - samples:   of a replica on another instance, the samples the rows of its batch are
 *              (remote/rows.js), or undefined
 * Resolves to { host, kept } per result: a tensor on the host (null where nothing needs it), and
 * what to feed a later stage here (the same tensor, on a device whose memory is the host's). Both
 * are the caller's to dispose.
 */
export async function runStage(replica, name, { feeds, variables, batch, stays, leaves, samples }, randomStep) {
    if (replica.runKept) {
        return replica.runKept(name, { feeds, variables, batch, stays, leaves, samples }, randomStep);
    }
    const now = (turns.get(replica) ?? Promise.resolve()).catch(() => {}).then(() => runHere(replica, name, { feeds, variables, batch, stays, leaves }, randomStep));
    turns.set(replica, now);
    return now;
}

// Local replicas run one stage at a time: two parts' stages of a section could otherwise interleave on
// a device whose step waits midway (threads, a GPU's reads), and the gradient steps of a batch in
// parts add to sums there (microbatches.js). Another instance answers in order itself.
const turns = new WeakMap();

async function runHere(replica, name, { feeds, variables, batch, stays, leaves }, randomStep) {
    const keep = replica.onDevice && stays.some(Boolean);
    const results = await replica.run(name, { feeds, variables, batch, keep }, randomStep);
    if (!keep) {
        return results.map((tensor) => ({ "host": tensor, "kept": tensor }));
    }
    const read = await Promise.allSettled(results.map((tensor, index) => (!leaves[index] ? null : (tensor.resource === "host" ? tensor : tensor.to("host")))));
    const failed = read.find((outcome) => outcome.status === "rejected");
    if (failed) {
        results.forEach((tensor) => tensor.dispose());
        read.forEach((outcome) => outcome.value?.dispose());
        throw failed.reason;
    }
    return results.map((tensor, index) => ({ "host": read[index].value, "kept": tensor }));
}
