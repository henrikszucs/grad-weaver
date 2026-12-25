// Samples that stay on another instance, or that it loads itself (steps 7 and 9 of the distribution
// plan): the rows of a batch that a replica there computes are named by the samples' numbers
// (data/dataset.js), and only those it does not hold yet travel; where it offers the dataset's
// `remoteLoader` (offerResources' `loaders`) and a sample's definition is JSON, the definition
// travels instead, and the loader there makes the sample (a definition comes from the other side:
// a loader that takes a file path checks it). Of those, it keeps what the budget allows (the
// dataset's `cacheMemory.remote`, and the `cacheMemory` of the offer), and puts each share
// together from what it holds and what came. Both sides count a row's bytes alike, from its shape
// and dtype, so they agree on what is kept. Nothing is dropped: an epoch passes over everything
// once, where dropping the least recently used sample is the worst choice. The rows go with the
// replica on the other instance.

import { Tensor, VALUES } from "../../core/tensor/index.js";
import { sampleOf } from "../../data/sample.js";
import { gatherRows as gather } from "../batch-shares.js";

// The values of one row of a tensor, and the bytes of one row of each tensor, added up.
const widthOf = (tensor) => tensor.shape.slice(1).reduce((product, size) => product * size, 1);
const rowBytes = (tensors) => tensors.reduce((sum, tensor) => sum + widthOf(tensor) * tensor[VALUES].BYTES_PER_ELEMENT, 0);

// True where a definition travels as JSON unchanged: strings, finite numbers, booleans, null, and
// arrays and plain objects of them (not a typed array, a Date, a Map, which JSON changes).
function isJson(value, depth = 0) {
    if (value === null || typeof value === "string" || typeof value === "boolean") {
        return true;
    }
    if (typeof value === "number") {
        return Number.isFinite(value);
    }
    if (depth > 64 || typeof value !== "object") {
        return false;
    }
    if (Array.isArray(value)) {
        return value.every((each) => isJson(each, depth + 1));
    }
    return Object.getPrototypeOf(value) === Object.prototype && Object.values(value).every((each) => isJson(each, depth + 1));
}

/** On the side that trains: what a replica on another instance holds, and what a run sends it. */
export class HeldRows {
    #held = new Set();
    #used = 0;
    #cap;
    #loaders;

    /**
     * `cap`: the bytes the other instance lets samples take there (Infinity: no limit of its own);
     * `loaders`: the names of the loaders it offers.
     */
    constructor(cap = Infinity, loaders = []) {
        this.#cap = cap;
        this.#loaders = new Set(loaders);
    }

    /** True where the other instance holds sample `number`. */
    holds(number) {
        return this.#held.has(number);
    }

    /** True where a run's samples are worth naming: kept there, or loaded there. */
    names({ budget, loader }) {
        return budget > 0 || this.#loaders.has(loader);
    }

    /**
     * What a run of a share sends: `numbers` (its samples, in order), `feeds` (input name -> a
     * tensor of their rows), `budget` (the dataset's bytes on another instance), and `definitions`
     * and `loader` where the dataset names one. { feeds: the rows that travel (new tensors, the
     * caller's), rows: the message's part, forget(): takes back what the plan noted as kept there }.
     */
    plan(numbers, feeds, { budget, definitions, loader }) {
        const inputs = Object.keys(feeds);
        const bytes = rowBytes(Object.values(feeds));
        const limit = Math.min(budget, this.#cap);
        const loads = this.#loaders.has(loader);
        const load = numbers.map((number, index) => (!this.#held.has(number) && loads && isJson(definitions?.[index]) ? definitions[index] : null));
        const sent = numbers.map((number, index) => !this.#held.has(number) && load[index] === null);
        const keep = numbers.map((number) => {
            if (this.#held.has(number) || this.#used + bytes > limit) {
                return false;
            }
            this.#used += bytes;
            this.#held.add(number);
            return true;
        });
        // Where the run fails, the other instance kept none of them: they are sent again.
        const forget = () => numbers.forEach((number, index) => {
            if (keep[index] && this.#held.delete(number)) {
                this.#used -= bytes;
            }
        });
        const positions = sent.flatMap((each, index) => (each ? [index] : []));
        return {
            forget,
            "feeds": Object.fromEntries(inputs.map((input) => [input, gather(feeds[input], positions)])),
            "rows": { numbers, inputs, sent, keep, ...(load.some((each) => each !== null) ? { load, loader } : {}) }
        };
    }
}

// The rows of a loaded sample by input: its x for the model's inputs, its y for the targets, its
// weight (1 without one) for the sample weights, in the order of `inputs`.
async function loadedRows(loaders, loader, definition, inputs, counts) {
    const load = loaders.get(loader);
    if (typeof load !== "function") {
        throw new RangeError(`The other instance asked for loader "${String(loader)}", which is not offered here.`);
    }
    const sample = sampleOf(await load(definition), definition);
    try {
        const tensors = [...sample.x, ...sample.y];
        if (sample.x.length !== counts.x || sample.y.length !== counts.y) {
            throw new RangeError(`Loader "${loader}" gave a sample of ${sample.x.length} "x" and ${sample.y.length} "y" tensor(s), where the model takes ${counts.x} and ${counts.y}.`);
        }
        const values = await Promise.all(tensors.map(async (tensor) => (tensor.resource === "host" ? tensor[VALUES] : (await tensor.to("host"))[VALUES])));
        const rows = new Map(inputs.slice(0, tensors.length).map((input, index) => [input, values[index]]));
        if (inputs.length > tensors.length) {
            rows.set(inputs.at(-1), Float32Array.of(sample.weight ?? 1));
        }
        return rows;
    } finally {
        [...sample.x, ...sample.y].forEach((tensor) => tensor.dispose());
    }
}

/** On the side that offers: the rows a replica keeps, and a share put together from them. */
export class KeptRows {
    // Number -> input name -> a row's values.
    #rows = new Map();
    #used = 0;
    #cap;
    #loaders;

    /** `cap`: the bytes samples may take; `loaders`: name -> loader, those offered. */
    constructor(cap = Infinity, loaders = new Map()) {
        this.#cap = cap;
        this.#loaders = loaders;
    }

    /**
     * The feeds of a run whose rows were named (`rows`: { numbers, inputs, sent, keep, load?,
     * loader? }): each input of `inputs` with every row, from `feeds` (the rows sent), those kept
     * here and those loaded here (`counts`: the model's x and y tensors); the rows that are to be
     * kept are kept. The tensors are new, the caller's.
     */
    async assemble({ numbers, inputs, sent, keep, load = null, loader = null }, feeds, counts) {
        if (!Array.isArray(numbers) || !Array.isArray(inputs) || !Array.isArray(sent) || !Array.isArray(keep) || sent.length !== numbers.length || keep.length !== numbers.length || (load !== null && load.length !== numbers.length)) {
            throw new TypeError("A run's rows are not as the protocol has them.");
        }
        for (const input of inputs) {
            if (!(feeds[input] instanceof Tensor)) {
                throw new TypeError(`A run's rows name input "${String(input)}", which it does not feed.`);
            }
        }
        // A batch names each sample once: a kept row named many times would be copied as often.
        if (new Set(numbers).size !== numbers.length) {
            throw new RangeError("A run's rows name a sample more than once.");
        }
        const bytes = rowBytes(inputs.map((input) => feeds[input]));
        const loaded = new Map();
        for (const [index, definition] of (load ?? []).entries()) {
            if (definition !== null) {
                loaded.set(index, await loadedRows(this.#loaders, loader, definition, inputs, counts));
            }
        }
        const assembled = {};
        for (const input of inputs) {
            const given = feeds[input];
            const values = given[VALUES];
            const width = widthOf(given);
            // Every row is found before the result is made: its size is the other instance's word,
            // and only rows that were sent, loaded or kept here stand behind it.
            let next = 0;
            const rows = numbers.map((number, index) => {
                const row = sent[index] ? (next < given.shape[0] ? values.subarray(next * width, (++next) * width) : undefined) : loaded.get(index)?.get(input) ?? this.#rows.get(number)?.get(input);
                if (row === undefined) {
                    throw new RangeError(`The other instance named sample ${String(number)}, which is not kept here.`);
                }
                if (row.length !== width) {
                    throw new RangeError(`Sample ${String(number)} has ${row.length} values for input "${input}", where the model takes ${width}.`);
                }
                return row;
            });
            const result = new values.constructor(numbers.length * width);
            rows.forEach((row, index) => result.set(row, index * width));
            assembled[input] = new Tensor(result, [numbers.length, ...given.shape.slice(1)], { "dtype": given.dtype });
        }
        numbers.forEach((number, index) => {
            if (keep[index] && !this.#rows.has(number) && this.#used + bytes <= this.#cap) {
                this.#used += bytes;
                this.#rows.set(number, new Map(inputs.map((input) => {
                    const width = widthOf(assembled[input]);
                    return [input, assembled[input][VALUES].slice(index * width, (index + 1) * width)];
                })));
            }
        });
        return assembled;
    }

    // The bytes kept.
    get used() {
        return this.#used;
    }
}
