// Dataset: turns data definitions into batches. See "Inputs and data" in
// docs/plans/2026-11-27-core-architecture.md.
//
// A dataset holds *definitions* (anything: a file name, an object, ...) and a *loader* that
// turns one definition into one sample { x, y }, without a batch dimension. Samples are
// loaded when a batch needs them, and stacked into tensors with a leading batch dimension:
// on the GPU resource that holds them all, or on the host (stack.js).

import { Random, requireSeed } from "../core/random.js";
import { Tensor } from "../core/tensor/index.js";
import { cacheLimits, SampleCache } from "./cache.js";
import { describe, disposeSample, tensorList, unpin } from "./sample.js";
import { stackAll } from "./stack.js";

// For the model: an async iterator over the batches of one epoch.
export const BATCHES = Symbol("gradweaver.dataset.batches");
// For gw.precision: the samples per batch.
export const BATCH_SIZE = Symbol("gradweaver.dataset.batchSize");

function positiveInteger(value, name) {
    if (!Number.isInteger(value) || value < 1) {
        throw new TypeError(`Dataset option "${name}" must be a positive integer.`);
    }
    return value;
}

export class Dataset {
    #loader;
    #options;
    // One entry per definition: { definition, sample, bytes }. `sample` is set while cached.
    #entries = [];
    // The samples kept, and where (cache.js).
    #cache;

    /**
     * @param loader  async (definition) => { x, y }: one sample, without a batch dimension.
     *                x and y are each a Tensor, or an array of Tensors for a model with several
     *                inputs or outputs. The dataset takes ownership of the tensors and disposes them.
     * @param options
     * - seed:          seed for `shuffle` and `split`. Default 0.
     * - cacheMemory:   the memory loaded samples may take where kept (cache.js): a size (bytes,
     *                  or a string such as "512MB") for each place, or { host, gpu }. Samples
     *                  beyond it are loaded again when needed. Default 0 (no caching).
     * - batch:         samples per batch. Default 1.
     * - shuffle:       reorder the definitions before every epoch. Default false.
     * - dropRemainder: skip a last batch that is smaller than `batch`. Default false.
     * - concurrency:   loader calls that may run at once. Default 1.
     */
    constructor(loader, options = {}) {
        if (typeof loader !== "function") {
            throw new TypeError("A Dataset needs a loader function: async (definition) => ({ x, y }).");
        }
        if (options === null || typeof options !== "object") {
            throw new TypeError("Dataset options must be an object.");
        }
        const { seed = 0, cacheMemory = 0, batch = 1, shuffle = false, dropRemainder = false, concurrency = 1 } = options;
        requireSeed(seed, "Dataset option \"seed\"");
        this.#cache = new SampleCache(cacheLimits(cacheMemory));
        this.#loader = loader;
        this.#options = Object.freeze({
            seed,
            cacheMemory,
            "batch": positiveInteger(batch, "batch"),
            "shuffle": Boolean(shuffle),
            "dropRemainder": Boolean(dropRemainder),
            "concurrency": positiveInteger(concurrency, "concurrency")
        });
    }

    // Number of definitions.
    get size() {
        return this.#entries.length;
    }

    get [BATCH_SIZE]() {
        return this.#options.batch;
    }

    add(...definitions) {
        for (const definition of definitions) {
            this.#entries.push({ definition, "sample": null, "bytes": 0, "place": null });
        }
    }

    /**
     * Moves a random share of the definitions added so far into a new dataset and returns it.
     * The choice follows the seed. The new dataset has the same loader and options, so each
     * of the two may cache up to `cacheMemory` bytes.
     */
    split(ratio) {
        if (!(ratio >= 0 && ratio <= 1)) {
            throw new RangeError("split() takes a ratio between 0 and 1.");
        }
        const count = Math.round(this.#entries.length * ratio);
        const positions = new Random(this.#options.seed, "split").shuffle(this.#entries.map((_, index) => index));
        const moved = new Set(positions.slice(0, count));

        const other = new Dataset(this.#loader, this.#options);
        // Both keep their definitions in the order they were added.
        other.#entries = this.#entries.filter((_, index) => moved.has(index));
        this.#entries = this.#entries.filter((_, index) => !moved.has(index));
        for (const entry of other.#entries) {
            this.#cache.release(entry.place, entry.bytes);
            other.#cache.keep(entry.place, entry.bytes);
        }
        return other;
    }

    // Frees the cached samples. The dataset can still be used; samples are loaded again.
    // A sample that a batch is being built from right now is freed when that batch is done.
    dispose() {
        for (const entry of this.#entries) {
            if (entry.sample) {
                this.#drop(entry);
            }
        }
    }

    // Stops keeping an entry's sample, which is freed once no batch is built from it.
    #drop(entry) {
        const { sample } = entry;
        this.#cache.release(entry.place, entry.bytes);
        [entry.sample, entry.place, entry.bytes] = [null, null, 0];
        sample.cached = false;
        if (sample.pins === 0) {
            disposeSample(sample);
        }
    }

    /**
     * The batches of one epoch: { x, y, size, dispose() }, where x and y are arrays of tensors
     * with a leading batch dimension. The caller disposes each batch. `target`: { resource,
     * device } of the GPU of the model that runs on them, where the cache keeps samples first
     * (cache.js), or null.
     */
    async *[BATCHES](epoch = 0, target = null) {
        const { batch, shuffle, seed, dropRemainder } = this.#options;
        const order = [...this.#entries];
        if (shuffle) {
            // A different, repeatable order for every epoch.
            new Random(seed, `shuffle:${epoch}`).shuffle(order);
        }
        for (let start = 0; start < order.length; start += batch) {
            const entries = order.slice(start, start + batch);
            if (entries.length < batch && dropRemainder) {
                return;
            }
            const samples = await this.#loadAll(entries, target);
            let stacked;
            try {
                stacked = await stackAll(samples);
            } finally {
                // Samples are only needed until they are stacked; the cache keeps its own.
                samples.forEach(unpin);
            }
            const { x, y } = stacked;
            yield {
                x,
                y,
                "size": samples.length,
                "dispose": () => [...x, ...y].forEach((tensor) => tensor.dispose())
            };
        }
    }

    // Loads the samples of some entries, at most `concurrency` at a time, in their order.
    // Each sample is pinned for the caller, who unpins it when done.
    async #loadAll(entries, target) {
        const results = new Array(entries.length);
        let next = 0;
        let failed = false;
        const worker = async () => {
            // After a failure, the loader is not called for the entries that are left.
            while (next < entries.length && !failed) {
                const index = next++;
                try {
                    results[index] = await this.#load(entries[index], target);
                } catch (error) {
                    failed = true;
                    throw error;
                }
            }
        };
        const workers = Array.from({ "length": Math.min(this.#options.concurrency, entries.length) }, worker);
        try {
            await Promise.all(workers);
        } catch (error) {
            // Wait for the loader calls that are still running, then free what was produced.
            await Promise.allSettled(workers);
            results.filter(Boolean).forEach(unpin);
            throw error;
        }
        return results;
    }

    async #load(entry, target) {
        if (entry.sample && !this.#cache.usable(entry)) {
            // Kept on a GPU resource that is gone: loaded again.
            this.#drop(entry);
        }
        if (entry.sample) {
            entry.sample.pins++;
            return entry.sample;
        }
        let raw;
        // Called as a plain function: the loader is not given the dataset as `this`.
        const loader = this.#loader;
        try {
            raw = await loader(entry.definition);
        } catch (error) {
            throw new Error(`The dataset loader failed for definition ${describe(entry.definition)}: ${error?.message ?? error}`, { "cause": error });
        }
        if (raw === null || typeof raw !== "object") {
            throw new TypeError(`The loader must return { x, y }, but returned ${String(raw)} (definition: ${describe(entry.definition)}).`);
        }
        let sample;
        try {
            sample = { "x": tensorList(raw.x, "x", entry.definition), "y": tensorList(raw.y, "y", entry.definition), "pins": 1, "cached": false };
        } catch (error) {
            // The dataset owns what the loader returned, also when it cannot use it.
            [raw.x, raw.y].flat().forEach((item) => {
                if (item instanceof Tensor) {
                    item.dispose();
                }
            });
            throw error;
        }
        if (entry.sample) {
            // Another pass over the dataset loaded and cached this entry in the meantime.
            disposeSample(sample);
            entry.sample.pins++;
            return entry.sample;
        }
        let kept;
        try {
            kept = await this.#cache.admit(sample, target);
        } catch (error) {
            disposeSample(sample);
            throw error;
        }
        if (kept.place !== null && entry.sample) {
            // Another pass kept this entry while this one moved its sample.
            this.#cache.release(kept.place, kept.bytes);
        } else if (kept.place !== null) {
            kept.sample.cached = true;
            [entry.sample, entry.place, entry.bytes] = [kept.sample, kept.place, kept.bytes];
        }
        return kept.sample;
    }
}
