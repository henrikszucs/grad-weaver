// The order of the calls on a model, and its end. Calls run one after the other, in the order
// they were made, except while fit() waits for one of its callbacks, and calls that only read the
// model (predictions on replicas), which run beside each other; dispose() marks the model,
// which is freed once nothing runs any more. The Model (model.js) runs every method but plan()
// and diagnostics() through its queue.

export class CallQueue {
    // Calls on one model run one after the other, in the order they were made.
    #tail = Promise.resolve();
    // The last call that ran alone, which those that may run beside others wait for.
    #alone = Promise.resolve();
    // Greater than 0 while a callback of fit() runs; calls made meanwhile run at once.
    #insideCallback = 0;
    // Calls that are running (more than one only through callbacks).
    #running = 0;
    // True once dispose() was called; the memory is freed when nothing runs any more.
    #disposed = false;
    #freed = false;
    #check;
    #free;
    // Told once the model is disposed (onDisposed()).
    #listeners = new Set();

    /**
     * - check(): runs before every call but dispose(), and throws if the model cannot run it
     *            (its resource was removed)
     * - free():  frees the model's memory; called once, when it is disposed and nothing runs
     */
    constructor({ check, free }) {
        this.#check = check;
        this.#free = free;
    }

    get disposed() {
        return this.#disposed;
    }

    /**
     * Has `listener` called once the model is disposed, in dispose()'s turn: a Computation that
     * names the model lets go of its steps (ops/eager/models.js). Returns what stops it.
     */
    onDisposed(listener) {
        this.#listeners.add(listener);
        return () => this.#listeners.delete(listener);
    }

    /**
     * Runs `task` after the calls made before it; with `beside`, at the same time as the calls
     * next to it that have it too.
     *
     * While fit() waits for one of its callbacks, calls on the model run at once instead:
     * fit() is waiting for that callback, so a call made from it would never get its turn in
     * the queue. Such a call cannot be told apart from one made elsewhere at that moment, so
     * every call is safe to run in the middle of training, also one that outlives the
     * callback: each pass over a dataset counts its metrics in accumulators of its own, and
     * dispose() only marks the model, which is freed when nothing runs any more.
     */
    enqueue(task, { beside = false } = {}) {
        return this.#schedule(async () => {
            if (this.#disposed) {
                throw new Error("This model has been disposed.");
            }
            this.#check();
            this.#running++;
            try {
                return await task();
            } finally {
                this.#running--;
                this.#freeIfIdle();
            }
        }, beside);
    }

    // Marks the model disposed, in its turn as enqueue() would run it, and calls `release`.
    // The memory is freed at once if nothing runs, or else when the last running call ends.
    dispose(release) {
        return this.#schedule(async () => {
            this.#disposed = true;
            release();
            this.#listeners.forEach((listener) => listener());
            this.#listeners.clear();
            this.#freeIfIdle();
        });
    }

    // Runs a callback of fit(), if it is a function. Calls made while it runs run at once.
    async callback(callback, ...args) {
        if (typeof callback !== "function") {
            return;
        }
        this.#insideCallback++;
        try {
            await callback(...args);
        } finally {
            this.#insideCallback--;
        }
    }

    #schedule(run, beside = false) {
        if (this.#insideCallback > 0) {
            return run();
        }
        const result = (beside ? this.#alone : this.#tail).then(run);
        const ended = result.catch(() => {});
        if (beside) {
            this.#tail = Promise.all([this.#tail, ended]);
        } else {
            this.#tail = ended;
            this.#alone = ended;
        }
        return result;
    }

    #freeIfIdle() {
        if (this.#disposed && this.#running === 0 && !this.#freed) {
            this.#freed = true;
            this.#free();
        }
    }
}
