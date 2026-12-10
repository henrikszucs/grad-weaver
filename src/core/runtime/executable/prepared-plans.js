// The prepared plans of an executable, one per batch size (a plan whose results stay on the
// device is another one). A plan is prepared at the first run with its batch size and kept, so
// that later runs with that size do no setup and allocate nothing. Only the plans of the batch
// sizes used most recently are kept; the memory of the others is given back. The batch size of
// the first run is the step's own: plans of others are for any batch size, made of kernels that
// serve any where they can, so that a new size costs no new code (a GPU's shaders), while the
// step's own size keeps kernels made for it alone, which are faster.

// Batch-size key for steps without a batch dimension.
const NO_BATCH = "none";

// Prepared plans kept per executable: the last batch of an epoch is often smaller than the
// others, and training alternates with validation, so a few sizes are in use at a time.
const PLAN_LIMIT = 4;

export class PreparedPlans {
    #hasBatch;
    #build;
    #free;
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
     */
    constructor(hasBatch, build, free) {
        this.#hasBatch = hasBatch;
        this.#build = build;
        this.#free = free;
    }

    // The plan for a batch size: the kept one, or one prepared now, which may push out the plan
    // used least recently. That one is freed first, so that no more than PLAN_LIMIT plans hold
    // memory at any time, also while the new one is prepared.
    prepare(batch, keep = false) {
        const key = this.#keyOf(batch, keep);
        let plan = this.#plans.get(key);
        if (plan) {
            this.#plans.delete(key);   // moved to the end: most recently used
        } else {
            while (this.#plans.size >= PLAN_LIMIT) {
                const oldest = this.#plans.keys().next().value;
                this.#free(this.#plans.get(oldest));
                this.#plans.delete(oldest);
            }
            plan = this.#build(this.#sizeOf(batch), keep, this.#anyBatch(batch));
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
        const plan = this.#plans.get(key) ?? this.#build(this.#sizeOf(batch), false, this.#anyBatch(batch));
        const result = look(plan);
        if (!this.#plans.has(key)) {
            this.#free(plan);
        }
        return result;
    }

    // Frees every kept plan.
    clear() {
        for (const plan of this.#plans.values()) {
            this.#free(plan);
        }
        this.#plans.clear();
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
