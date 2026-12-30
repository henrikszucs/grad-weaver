// What a Runner (runner.js) tells of its resources, from its replicas and its sharing: what
// model.distribution() gives, and the plan of a step on a resource.

/** model.distribution()'s { mode, resources, estimates? }: per resource what it does. */
export function reportOf({ replicas, sharing, distribution }) {
    const mode = distribution?.mode === "sections" ? "sections" : (replicas.length > 1 ? "replicas" : "single");
    const each = sharing.report?.() ?? [{}];
    const { estimates } = distribution ?? {};
    return { mode, "resources": replicas.map((replica, index) => ({ "resource": replica.resource, ...each[index] })), ...(estimates ? { estimates } : {}) };
}

/**
 * The plan of the training (or gradient) step on `resource`, else its prediction or evaluation
 * step, for its share of the batch size of the last training step (`counters.lastBatch`).
 */
export function planOf({ replicas, sharing, counters }, resource) {
    const index = replicas.findIndex((replica) => replica.resource === resource);
    const replica = replicas[index];
    if (sharing.plan) {
        return sharing.plan(index, counters.lastBatch);
    }
    const name = ["train", "train:0", "gradients", "gradients:0", "predict", "evaluate"].find((step) => replica.has(step));
    return replica.plan(name, Math.max(1, sharing.shareOf?.(index, counters.lastBatch) ?? counters.lastBatch));
}
