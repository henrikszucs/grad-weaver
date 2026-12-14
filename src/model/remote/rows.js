// Samples that stay on another instance (step 7 of the distribution plan): the rows of a batch that
// a replica there computes are named by the samples' numbers (data/dataset.js), and only those it
// does not hold yet travel; of those, it keeps what the budget allows (the dataset's
// `cacheMemory.remote`, and the `cacheMemory` of the offer), and puts each share together from
// what it holds and what came. Both sides count a row's bytes alike, so they agree on what is kept.
// Nothing is dropped: an epoch passes over everything once, where dropping the least recently used
// sample is the worst choice. The rows go with the replica on the other instance.

import { Tensor, VALUES } from "../../core/tensor/index.js";
import { gatherRows as gather } from "../batch-shares.js";

// The bytes of one row of each tensor, added up.
const rowBytes = (tensors) => tensors.reduce((sum, tensor) => sum + tensor[VALUES].byteLength / Math.max(tensor.shape[0], 1), 0);

/** On the side that trains: what a replica on another instance holds, and what a run sends it. */
export class HeldRows {
    #held = new Set();
    #used = 0;
    #cap;

    /** `cap`: the bytes the other instance lets samples take there (Infinity: no limit of its own). */
    constructor(cap = Infinity) {
        this.#cap = cap;
    }

    /** True where the other instance holds sample `number`. */
    holds(number) {
        return this.#held.has(number);
    }

    /**
     * What a run of a share sends: `numbers` (its samples, in order), `feeds` (input name -> a
     * tensor of their rows) and `budget` (the dataset's bytes on another instance). Resolves to
     * { feeds: the rows not held there (new tensors, the caller's), rows: the message's part }.
     */
    plan(numbers, feeds, budget) {
        const inputs = Object.keys(feeds);
        const bytes = rowBytes(Object.values(feeds));
        const limit = Math.min(budget, this.#cap);
        const sent = numbers.map((number) => !this.#held.has(number));
        const keep = numbers.map((number, index) => {
            if (!sent[index] || this.#used + bytes > limit) {
                return false;
            }
            this.#used += bytes;
            this.#held.add(number);
            return true;
        });
        const positions = sent.flatMap((each, index) => (each ? [index] : []));
        return {
            "feeds": Object.fromEntries(inputs.map((input) => [input, gather(feeds[input], positions)])),
            "rows": { numbers, inputs, sent, keep }
        };
    }
}

/** On the side that offers: the rows a replica keeps, and a share put together from them. */
export class KeptRows {
    // Number -> input name -> { values, shape (a row's), dtype }.
    #rows = new Map();
    #used = 0;
    #cap;

    constructor(cap = Infinity) {
        this.#cap = cap;
    }

    /**
     * The feeds of a run whose rows were named (`rows`: { numbers, inputs, sent, keep }): each input
     * of `inputs` with every row, from `feeds` (the rows sent) and from those kept here; the rows
     * sent that are to be kept are kept. The tensors are new, the caller's.
     */
    assemble({ numbers, inputs, sent, keep }, feeds) {
        if (!Array.isArray(numbers) || !Array.isArray(inputs) || !Array.isArray(sent) || !Array.isArray(keep) || sent.length !== numbers.length || keep.length !== numbers.length) {
            throw new TypeError("A run's rows are not as the protocol has them.");
        }
        const bytes = rowBytes(inputs.map((input) => feeds[input]).filter(Boolean));
        const assembled = {};
        for (const input of inputs) {
            const given = feeds[input];
            if (!(given instanceof Tensor)) {
                throw new TypeError(`A run's rows name input "${String(input)}", which it does not feed.`);
            }
            const values = given[VALUES];
            // A row's values, from the shape: no row may have come.
            const width = given.shape.slice(1).reduce((product, size) => product * size, 1);
            const result = new values.constructor(numbers.length * width);
            let next = 0;
            numbers.forEach((number, index) => {
                if (sent[index]) {
                    result.set(values.subarray(next * width, (next + 1) * width), index * width);
                    next++;
                    return;
                }
                const row = this.#rows.get(number)?.get(input);
                if (row === undefined) {
                    throw new RangeError(`The other instance named sample ${String(number)}, which is not kept here.`);
                }
                result.set(row, index * width);
            });
            assembled[input] = new Tensor(result, [numbers.length, ...given.shape.slice(1)], { "dtype": given.dtype });
        }
        numbers.forEach((number, index) => {
            if (keep[index] && sent[index] && !this.#rows.has(number) && this.#used + bytes <= this.#cap) {
                this.#used += bytes;
                const width = (input) => assembled[input][VALUES].length / numbers.length;
                this.#rows.set(number, new Map(inputs.map((input) => [input, assembled[input][VALUES].slice(index * width(input), (index + 1) * width(input))])));
            }
        });
        return assembled;
    }

    // The bytes kept.
    get used() {
        return this.#used;
    }
}
