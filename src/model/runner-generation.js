// What a Runner (runner.js) gives generation (model/generation/): a step of the decoding pass, on the
// primary with its results kept on its GPU, or stage by stage on a model's sections; the
// Computations that generation keeps (a prompt's step selected, rows gathered), compiled once per
// shape and freed with the model; and rows of the values that a Stepper holds between steps moved,
// on their GPU, on the host, or on the sections where they stay.

import { reorderRows } from "./generation/rows.js";

export class RunnerGeneration {
    #sharing;
    #primary;
    #counters;
    #kept = new Map();

    /** For a Runner: its sharing, a function giving its primary replica, and its counters. */
    constructor({ sharing, primary, counters }) {
        this.#sharing = sharing;
        this.#primary = primary;
        this.#counters = counters;
    }

    /**
     * Runs a step of generation ("decode", "prefill" or "held") on the primary, its results kept
     * on its GPU; of a model in sections, stage by stage on them. `stores`: the averages' stores
     * (Runner.averagedStores()), or null.
     */
    decodeStep(name, feeds, stores = null) {
        if (this.#sharing.decode) {
            return this.#sharing.decode(name, feeds, stores);
        }
        const primary = this.#primary();
        return primary.run(name, { feeds, "variables": stores?.[0] ?? primary.variables, "keep": primary.onDevice }, this.#counters.step);
    }

    /** What generation keeps, made by make() at the first ask for `key`, freed with the model. */
    kept(key, make) {
        return this.#kept.get(key) ?? this.#kept.set(key, make()).get(key);
    }

    /**
     * `tensors` ([batch, ...] each) with their rows in the order `rows` (generation/rows.js): new
     * tensors in place of the old, which are freed. Of a model in sections, those that stay on a
     * section are gathered there and keep their stand-ins (distribution/sections/kept.js).
     */
    reorder(tensors, rows) {
        const gather = (values) => reorderRows(values, rows, (key, make) => this.kept(key, make));
        return this.#sharing.reorderKept?.(tensors, gather) ?? gather(tensors);
    }

    // Frees what generation kept, and of a model in sections what it left on them.
    dispose() {
        this.#kept.forEach((value) => value.dispose());
        this.#kept.clear();
        this.#sharing.disposeKept?.();
    }
}
