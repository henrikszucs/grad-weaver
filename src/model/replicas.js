// A model's replicas (replica.js, and remote/remote-replica.js for another instance's resource):
// one per resource, the primary first, which the runner (runner.js) holds. Made together, and
// a replica whose resource the application removed is dropped, so that the model goes on without
// it (see "Multiple resources" in docs/plans/2026-11-27-core-architecture.md).

import { getResource } from "../backend/registry.js";
import { RemoteReplica } from "./remote/remote-replica.js";
import { Replica, STEPS } from "./replica.js";

// The replica of a model on a resource: a local one, or one on another instance ("remote").
export function replicaOn(built, resource, compile, names, held) {
    return getResource(resource).backend === "remote" ? new RemoteReplica(built, resource, compile, names, held) : new Replica(built, resource, compile, names, held);
}

/**
 * The replicas of a model (what model/build made) on `resources`, the first the primary, with
 * the steps compiled. On several resources the others hold only what their steps read, and
 * their metrics' accumulators; with `equal` they predict too; with `alone` each holds everything
 * and trains on its own (distribution/rounds.js). Frees what it made if one fails.
 */
export function makeReplicas(built, resources, compile, { equal = false, alone = false } = {}) {
    const replicas = [];
    try {
        if (resources.length === 1 || alone) {
            resources.forEach((resource) => replicas.push(replicaOn(built, resource, compile, STEPS.single)));
        } else {
            const held = [...built.replicated, ...built.metricVariables, ...built.split?.residuals ?? []];
            resources.forEach((resource, index) => {
                replicas.push(index === 0 ? replicaOn(built, resource, compile, STEPS.primary) : replicaOn(built, resource, compile, equal ? STEPS.equal : STEPS.other, held));
            });
        }
    } catch (error) {
        replicas.forEach((replica) => replica.dispose());
        throw error;
    }
    return replicas;
}

// True once the application removed a replica's resource (its id may name another one by now).
function removed(replica) {
    try {
        return getResource(replica.resource).device !== replica.device;
    } catch {
        return true;
    }
}

/**
 * Frees and takes out of `replicas` (in place) every one but the primary whose resource the
 * application removed, or with `lost` also those that were lost. The primary stays: the weights are
 * its, and a model whose primary is gone cannot run. Returns the indices of those that stay.
 */
export function dropRemoved(replicas, { lost = false } = {}) {
    const stay = replicas.map((_, index) => index).filter((index) => index === 0 || !(removed(replicas[index]) || (lost && replicas[index].device.alive === false)));
    const gone = replicas.filter((_, index) => !stay.includes(index));
    const left = stay.map((index) => replicas[index]);
    replicas.splice(0, replicas.length, ...left);
    gone.forEach((replica) => replica.dispose());
    return stay;
}
