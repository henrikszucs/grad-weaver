// The order of the calls on a model, and its end. Calls run one after the other, in the order
// they were made, except while fit() waits for one of its callbacks; dispose() marks the model,
// which is freed once nothing runs any more. The Model (model.js) runs every method but plan()
// and diagnostics() through its queue.

export class CallQueue {
    // Calls on one model run one after the other, in the order they were made.
    #tail = Promise.resolve();
    // Greater than 0 while a callback of fit() runs; calls made meanwhile run at once.
    #insideCallback = 0;
    // Calls that are running (more than one only through callbacks).
    #running = 0;
    // True once dispose() was called; the memory is freed when nothing runs any more.
    #disposed = false;
    #freed = false;
    #check;
    #free;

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
     * Runs `task` after the calls made before it.
     *
     * While fit() waits for one of its callbacks, calls on the model run at once instead:
     * fit() is waiting for that callback, so a call made from it would never get its turn in
     * the queue. Such a call cannot be told apart from one made elsewhere at that moment, so
     * every call is safe to run in the middle of training, also one that outlives the
     * callback: each pass over a dataset counts its metrics in accumulators of its own, and
     * dispose() only marks the model, which is freed when nothing runs any more.
     */
    enqueue(task) {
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
        });
    }

    // Marks the model disposed, in its turn as enqueue() would run it, and calls `release`.
    // The memory is freed at once if nothing runs, or else when the last running call ends.
    dispose(release) {
        return this.#schedule(async () => {
            this.#disposed = true;
            release();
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

    #schedule(run) {
        if (this.#insideCallback > 0) {
            return run();
        }
        const result = this.#tail.then(run);
        this.#tail = result.catch(() => {});
        return result;
    }

    #freeIfIdle() {
        if (this.#disposed && this.#running === 0 && !this.#freed) {
            this.#freed = true;
            this.#free();
        }
    }
}
