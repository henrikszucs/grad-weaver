// Variables' values on their way between the replicas of a model on several resources
// (parallel.js): read from one store and given to others, several in one message where a store is
// on another instance (remote/remote-replica.js), so that a step costs it one round trip, not one
// per variable.

import { sizeOf } from "../core/graph/shape.js";

// The most values that travel together, so that a large model is not copied whole at once, and no
// message grows with it: 2^22, 16 MiB of float32. A variable larger than that travels alone.
const GROUP_VALUES = 2 ** 22;

/** The variables `names` of a graph in groups that travel together (GROUP_VALUES), in order. */
export function groupsOf(graph, names, limit = GROUP_VALUES) {
    const groups = [];
    let count = Infinity;
    for (const name of names) {
        const size = sizeOf(graph.getVariable(name).shape);
        if (count + size > limit) {
            groups.push([]);
            count = 0;
        }
        groups.at(-1).push(name);
        count += size;
    }
    return groups;
}

/**
 * Copies of the values of the variables `names` in a replica's store, or one of its stores of a
 * pass: a GPU's read from the device, another instance's in one round trip.
 */
export async function copiesOf(store, names) {
    if (store.readAll) {
        return store.readAll(names);
    }
    const copies = [];
    for (const name of names) {
        copies.push((await store.hostData(name)).slice());
    }
    return copies;
}

/** Gives a replica's store the `values` of the variables `names`, which stay the caller's. */
export function giveTo(store, names, values) {
    if (store.setAll) {
        store.setAll(names, values);
    } else {
        names.forEach((name, index) => store.set(name, values[index].slice()));
    }
}

/**
 * The mean of values (typed arrays of one length) weighted by `weights`, in float64, as the first's
 * type; of values that are not floats (a count), the first's (rounds, distribution/rounds.js).
 */
export function meanOfValues(values, weights) {
    const [first] = values;
    if (!(first instanceof Float32Array || first instanceof Float64Array || first instanceof Float16Array)) {
        return first.slice();
    }
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    const sum = new Float64Array(first.length);
    values.forEach((each, index) => each.forEach((value, at) => {
        sum[at] += value * weights[index];
    }));
    return first.constructor.from(sum, (value) => value / total);
}
