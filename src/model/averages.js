// Reading a model with the running averages of its weights (an optimizer's `ema`,
// build/average.js) in the place of the weights: options.weights "average" of evaluate(),
// predict(), generate() and getWeights(), and export()'s `average`. The averages are variables of
// the optimizer, so no pass is built for them: a step reads a variable store in which each weight
// has its average's values. Where a replica holds the averages itself, in a store of this
// instance, that is a view of its store (RenamedVariables); a replica that does not (on several
// resources the optimizer's state is the primary's), or whose store is on another instance,
// gets a store of its own with the weights set to the averages.

import { RenamedVariables } from "../core/runtime/variables/renamed.js";
import { RemoteStore } from "./remote/remote-store.js";
import { copiesOf, giveTo, groupsOf } from "./values.js";

/**
 * Resolves to the averages that are read in the place of weights now, weight name -> its
 * average's: of the optimizers that have updated at least once (until then an average is the
 * weight; none then). `store` is the model's variable store, which the flags are read from.
 * Throws where the model keeps no averages, naming `what`.
 */
export async function averagedNames(built, store, what) {
    if (built.averages === null) {
        throw new TypeError(`${what}: this model keeps no averages of its weights. Give its optimizer "ema", e.g. { "decay": 0.999 }.`);
    }
    const names = new Map();
    for (const group of built.averages) {
        const [started] = await store.hostData(group.flag);
        if (started !== 0) {
            group.names.forEach((average, name) => names.set(name, average));
        }
    }
    return names;
}

/**
 * Resolves to view(store) for a model's averages: a store's view with every averaged weight as
 * its average, for reading values from the model's store (getWeights(), export()).
 */
export async function averagedView(built, store, what) {
    const names = await averagedNames(built, store, what);
    return (viewed) => (names.size === 0 ? viewed : new RenamedVariables(viewed, names));
}

/** The names of every variable that an optimizer's averaging keeps: the averages, and the flags. */
export function averageVariables(built) {
    return (built.averages ?? []).flatMap((group) => [group.flag, ...group.names.values()]);
}

/**
 * The stores that steps read the averages through (`names`: averagedNames()), one per replica of
 * a model ({ built, replicas, sharing }), each with the variables `ownOf(index)` of its own (a
 * pass's accumulators); with `all` false, the primary's alone. A replica reads its own averages
 * where each holds its optimizer's state (`sharing.holdsAll`: rounds; sections, the averages of
 * the weights it owns), else the primary's. Resolves to { stores, dispose() }.
 */
export async function averagedStores({ built, replicas, sharing }, names, { ownOf = () => [], all = true } = {}) {
    const made = [];
    const stores = [];
    try {
        for (const [index, replica] of (all ? replicas : replicas.slice(0, 1)).entries()) {
            const from = sharing.holdsAll ? replica.variables : replicas[0].variables;
            if (from === replica.variables && !(from instanceof RemoteStore)) {
                made.push(replica.variables.withOwn(ownOf(index)));
                stores.push(new RenamedVariables(made.at(-1), names));
                continue;
            }
            const weights = [...names.keys()].filter((name) => (sharing.ownerOf?.(name) ?? index) === index);
            const store = replica.variables.withOwn([...ownOf(index), ...weights]);
            made.push(store);
            stores.push(store);
            for (const group of groupsOf(built.graph, weights)) {
                giveTo(store, group, await copiesOf(from, group.map((name) => names.get(name))));
            }
        }
    } catch (error) {
        made.forEach((store) => store.dispose());
        throw error;
    }
    return { stores, "dispose": () => made.forEach((store) => store.dispose()) };
}
