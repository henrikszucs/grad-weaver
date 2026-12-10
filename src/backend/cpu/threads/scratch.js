// The scratch memory of a pool of threads (pool.js): shared memory for the typed arrays of a job
// that are not on shared memory (weights, input batches on "js"), which are copied there for the
// job, since a worker cannot read the calling thread's own memory.

export class JobScratch {
    #memory = null;
    #used = 0;

    /**
     * The job with each typed array that is not on shared memory replaced by a copy that is.
     * `copies` (a Map) gets each such array's copy. Arrays of values are taken as they are.
     */
    share(value, copies) {
        if (ArrayBuffer.isView(value)) {
            if (value.buffer instanceof SharedArrayBuffer) {
                return value;
            }
            if (!copies.has(value)) {
                copies.set(value, this.#copy(value));
            }
            return copies.get(value);
        }
        if (value === null || typeof value !== "object" || Array.isArray(value)) {
            return value;
        }
        return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, this.share(item, copies)]));
    }

    /** Gives the memory back for the next job. */
    release() {
        this.#used = 0;
    }

    // A copy of `array` in the scratch memory, which grows when it is too small (arrays already in
    // the old one keep it alive until the job ends).
    #copy(array) {
        let offset = Math.ceil(this.#used / 8) * 8;
        if (this.#memory === null || offset + array.byteLength > this.#memory.byteLength) {
            this.#memory = new SharedArrayBuffer(Math.max(array.byteLength, 2 * (this.#memory?.byteLength ?? 0), 1 << 20));
            offset = 0;
        }
        const copy = new array.constructor(this.#memory, offset, array.length);
        copy.set(array);
        this.#used = offset + array.byteLength;
        return copy;
    }
}
