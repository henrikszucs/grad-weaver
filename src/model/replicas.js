// A model's replicas (replica.js, and remote/remote-replica.js for another instance's resource):
// one per resource, the primary first, which the runner (runner.js) holds. Made together, and
// a replica whose resource the application removed is dropped, so that the model goes on without
// it (see "Multiple resources" in docs/plans/2026-11-27-core-architecture.md).

import { getResource } from "../backend/registry.js";
import { RemoteReplica } from "./remote/remote-replica.js";
import { Replica, STEPS } from "./replica.js";

// The replica of a model on a resource: a local one, or one on another instance ("remote").
function replicaOn(built, resource, compile, names, held) {
    return getResource(resource).backend === "remote" ? new RemoteReplica(built, resource, compile, names, held) : new Replica(built, resource, compile, names, held);
}

/**
 * The replicas of a model (what model/build made) on `resources`, the first the primary, with
 * the steps compiled. On several resources the others hold only what their steps read, and
 * their metrics' accumulators. Frees what it made if one fails.
 */
export function makeReplicas(built, resources, compile) {
    const replicas = [];
    try {
        if (resources.length === 1) {
            replicas.push(replicaOn(built, resources[0], compile, STEPS.single));
        } else {
            const metrics = new Set(built.metricVariables);
            const replicated = built.split?.replicated ?? [...built.graph.variables.keys()].filter((name) => !metrics.has(name));
            const held = [...replicated, ...built.metricVariables];
            resources.forEach((resource, index) => {
                replicas.push(index === 0 ? replicaOn(built, resource, compile, STEPS.primary) : replicaOn(built, resource, compile, STEPS.other, held));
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
 * application removed. The primary stays: the weights are its, and a model whose primary is
 * gone cannot run.
 */
export function dropRemoved(replicas) {
    for (let index = replicas.length - 1; index > 0; index--) {
        if (removed(replicas[index])) {
            replicas[index].dispose();
            replicas.splice(index, 1);
        }
    }
}
