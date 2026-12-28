// The prepared plans of an executable, one per batch size (a plan whose results stay on the
// device is another one). A plan is prepared at the first run with its batch size and kept, so
// that later runs with that size do no setup and allocate nothing. Only the plans of the batch
// sizes used most recently are kept; the memory of the others is given back. The batch size of
// the first run is the step's own: plans of others are for any batch size, made of kernels that
// serve any where they can, so that a new size costs no new code (a GPU's shaders), while the
// step's own size keeps kernels made for it alone, which are faster. On a resource with a limit of
// its memory, plans that other steps' work needs the room of are given up too (memory-limit.js).

import { limitOf, withoutLimit } from "../../memory-limit.js";

// Batch-size key for steps without a batch dimension.
const NO_BATCH = "none";

// Prepared plans kept per executable: the last batch of an epoch is often smaller than the
// others, and training alternates with validation, so a few sizes are in use at a time.
const PLAN_LIMIT = 4;

// Executables made so far, which tells the plans of one resource apart.
let executables = 0;

export class PreparedPlans {
    #hasBatch;
    #build;
    #free;
    #resource;
    #serial = ++executables;
    // The batch size of the first run, or undefined before it.
    #first;
    // Batch size -> prepared plan, least recently used first.
    #plans = new Map();

    /**
     * - hasBatch:     true if any shape of the step depends on the batch size; if not, one plan
     *                 serves every batch size
     * - build(batch, keep, anyBatch): prepares a plan; `batch` is undefined for a step without a
     *                 batch dimension, `keep` true for one whose results stay on the device,
     *                 `anyBatch` true for a batch size other than the first run's
     * - free(plan):   gives back the memory of a plan
     * - resource:     the id of the resource, for its limit, or null
     */
    constructor(hasBatch, build, free, resource = null) {
        this.#hasBatch = hasBatch;
        this.#build = build;
        this.#free = free;
        this.#resource = resource;
    }

    // The plan for a batch size: the kept one, or one prepared now, which may push out the plan
    // used least recently. That one is freed first, so that no more than PLAN_LIMIT plans hold
    // memory at any time, also while the new one is prepared.
    prepare(batch, keep = false) {
        const key = this.#keyOf(batch, keep);
        // Before the plan is made, so that its own memory does not push it out.
        limitOf(this.#resource)?.use(this.#tokenOf(key), () => this.#drop(key));
        let plan = this.#plans.get(key);
        if (plan) {
            this.#plans.delete(key);   // moved to the end: most recently used
        } else {
            while (this.#plans.size >= PLAN_LIMIT) {
                this.#drop(this.#plans.keys().next().value);
            }
            try {
                plan = this.#build(this.#sizeOf(batch), keep, this.#anyBatch(batch));
            } catch (error) {
                limitOf(this.#resource)?.forget(this.#tokenOf(key));
                throw error;
            }
            // Only once its plan is prepared: a size whose plan failed is not the step's own.
            this.#first ??= batch;
        }
        this.#plans.set(key, plan);
        return plan;
    }

    // What `look(plan)` returns for the plan of a batch size. A plan that is not kept is
    // prepared for this and freed again; kept plans keep their place in the order.
    inspect(batch, look) {
        const key = this.#keyOf(batch);
        const kept = this.#plans.get(key);
        if (kept) {
            return look(kept);
        }
        return withoutLimit(this.#resource, () => {
            const plan = this.#build(this.#sizeOf(batch), false, this.#anyBatch(batch));
            try {
                return look(plan);
            } finally {
                this.#free(plan);
            }
        });
    }

    // The bytes that the kept plans hold, on their device or the host.
    get bytes() {
        let total = 0;
        for (const plan of this.#plans.values()) {
            total += plan.bytes ?? 0;
        }
        return total;
    }

    // Frees every kept plan.
    clear() {
        [...this.#plans.keys()].forEach((key) => this.#drop(key));
    }

    // Gives back the memory of a kept plan.
    #drop(key) {
        limitOf(this.#resource)?.forget(this.#tokenOf(key));
        const plan = this.#plans.get(key);
        if (plan) {
            this.#plans.delete(key);
            this.#free(plan);
        }
    }

    // A plan's name among those of its resource.
    #tokenOf(key) {
        return `${this.#serial}/${key}`;
    }

    // The batch size build() is given, and whether its plan is for any batch size.
    #sizeOf(batch) {
        return this.#hasBatch ? batch : undefined;
    }

    #anyBatch(batch) {
        return this.#hasBatch && this.#first !== undefined && batch !== this.#first;
    }

    #keyOf(batch, keep = false) {
        return `${this.#hasBatch ? (batch ?? NO_BATCH) : NO_BATCH}${keep ? " kept" : ""}`;
    }
}
