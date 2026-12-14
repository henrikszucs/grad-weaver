// Reading a model with the running averages of its weights (an optimizer's `ema`,
// build/average.js) in the place of the weights: options.weights "average" of evaluate(),
// predict() and getWeights(), and export()'s `average`. The averages are variables of the
// optimizer, so a view of the variable store that gives each weight's average under the weight's
// name (RenamedVariables) is all a step needs: no pass is built for them.

import { RenamedVariables } from "../core/runtime/variables/renamed.js";

/**
 * Resolves to view(store) for a model's averages: a store's view with every averaged weight as
 * its average, of the optimizers that have updated at least once (until then an average is the
 * weight, and the store is given as it is). `store` is the model's variable store, which the
 * flags are read from. Throws where the model keeps no averages, naming `what`.
 */
export async function averagedView(built, store, what) {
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
    return (viewed) => (names.size === 0 ? viewed : new RenamedVariables(viewed, names));
}
