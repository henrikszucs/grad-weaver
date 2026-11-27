// Dataset: turns data definitions into batches. See "Inputs and data" in
// docs/plans/core-architecture.md.
//
// A dataset holds *definitions* (anything: a file name, an object, ...) and a *loader* that
// turns one definition into one sample { x, y }, without a batch dimension. Samples are
// loaded when a batch needs them, and stacked into tensors with a leading batch dimension.

import { getDType, sameDType } from "../core/dtype.js";
import { formatShape, sameShape, sizeOf } from "../core/graph/shape.js";
import { Random, requireSeed } from "../core/random.js";
import { Tensor, VALUES } from "../core/tensor.js";

// For the model: an async iterator over the batches of one epoch.
export const BATCHES = Symbol("gradweaver.dataset.batches");

function positiveInteger(value, name) {
    if (!Number.isInteger(value) || value < 1) {
        throw new TypeError(`Dataset option "${name}" must be a positive integer.`);
    }
    return value;
}

// A sample part (x or y) as an array of tensors.
function tensorList(value, part, definition) {
    const list = Array.isArray(value) ? value : [value];
    if (list.length === 0 || !list.every((item) => item instanceof Tensor)) {
        throw new TypeError(`The loader must return { x, y } where each is a Tensor or an array of Tensors; "${part}" is not (definition: ${describe(definition)}).`);
    }
    return list;
}

function describe(definition) {
    try {
        const text = JSON.stringify(definition);
        return text.length > 200 ? `${text.slice(0, 200)}...` : text;
    } catch {
        return String(definition);
    }
}

// Host bytes a sample occupies, for the cache budget.
function sampleBytes(sample) {
    let bytes = 0;
    for (const tensor of [...sample.x, ...sample.y]) {
        bytes += Math.ceil((sizeOf(tensor.shape) * getDType(tensor.dtype).bits) / 8);
    }
    return bytes;
}

function disposeSample(sample) {
    [...sample.x, ...sample.y].forEach((tensor) => tensor.dispose());
}

// A sample is used by the cache and by every batch that is being built from it. It is
// disposed when the last of them lets go: `pins` counts the batches, `cached` is the cache.
function unpin(sample) {
    sample.pins--;
    if (sample.pins === 0 && !sample.cached) {
        disposeSample(sample);
    }
}

// Stacks the k-th tensor of every sample into one tensor with a leading batch dimension.
function stack(samples, part, index) {
    const first = samples[0][part][index];
    const size = sizeOf(first.shape);
    const firstValues = first[VALUES];
    const values = new firstValues.constructor(size * samples.length);
    samples.forEach((sample, position) => {
        const tensor = sample[part][index];
        // Two names of one layout are one dtype; the batch takes the name of the first sample.
        if (!tensor || !sameShape(tensor.shape, first.shape) || !sameDType(tensor.dtype, first.dtype)) {
            throw new RangeError(`Samples of one dataset must have the same shapes and dtypes, but "${part}" has ${formatShape(first.shape)} ${first.dtype} and ${tensor ? `${formatShape(tensor.shape)} ${tensor.dtype}` : "nothing"}.`);
        }
        values.set(position === 0 ? firstValues : tensor[VALUES], position * size);
    });
    return new Tensor(values, [samples.length, ...first.shape], { "dtype": first.dtype });
}

// Stacks every tensor of the samples: { x: [Tensor], y: [Tensor] }. Nothing is left behind
// if a sample does not fit the others.
function stackAll(samples) {
    const made = [];
    try {
        const result = {};
        for (const part of ["x", "y"]) {
            const count = samples[0][part].length;
            const odd = samples.find((sample) => sample[part].length !== count);
            if (odd) {
                throw new RangeError(`Samples of one dataset must have the same number of tensors, but "${part}" has ${count} in one sample and ${odd[part].length} in another.`);
            }
            result[part] = samples[0][part].map((_, index) => {
                const tensor = stack(samples, part, index);
                made.push(tensor);
                return tensor;
            });
        }
        return result;
    } catch (error) {
        made.forEach((tensor) => tensor.dispose());
        throw error;
    }
}

export class Dataset {
    #loader;
    #options;
    // One entry per definition: { definition, sample, bytes }. `sample` is set while cached.
    #entries = [];
    #cachedBytes = 0;

    /**
     * @param loader  async (definition) => { x, y }: one sample, without a batch dimension.
     *                x and y are each a Tensor, or an array of Tensors for a model with several
     *                inputs or outputs. The dataset takes ownership of the tensors and disposes them.
     * @param options
     * - seed:          seed for `shuffle` and `split`. Default 0.
     * - cacheMemory:   most host memory, in bytes, that loaded samples may occupy. Samples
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
        if (typeof cacheMemory !== "number" || !(cacheMemory >= 0)) {
            throw new TypeError("Dataset option \"cacheMemory\" must be a number of bytes, 0 or more.");
        }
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

    add(...definitions) {
        for (const definition of definitions) {
            this.#entries.push({ definition, "sample": null, "bytes": 0 });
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
        other.#cachedBytes = other.#entries.reduce((sum, entry) => sum + entry.bytes, 0);
        this.#cachedBytes -= other.#cachedBytes;
        return other;
    }

    // Frees the cached samples. The dataset can still be used; samples are loaded again.
    // A sample that a batch is being built from right now is freed when that batch is done.
    dispose() {
        for (const entry of this.#entries) {
            const { sample } = entry;
            if (sample) {
                entry.sample = null;
                entry.bytes = 0;
                sample.cached = false;
                if (sample.pins === 0) {
                    disposeSample(sample);
                }
            }
        }
        this.#cachedBytes = 0;
    }

    /**
     * The batches of one epoch: { x, y, size, dispose() }, where x and y are arrays of tensors
     * with a leading batch dimension. The caller disposes each batch.
     */
    async *[BATCHES](epoch = 0) {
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
            const samples = await this.#loadAll(entries);
            let stacked;
            try {
                stacked = stackAll(samples);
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
    async #loadAll(entries) {
        const results = new Array(entries.length);
        let next = 0;
        let failed = false;
        const worker = async () => {
            // After a failure, the loader is not called for the entries that are left.
            while (next < entries.length && !failed) {
                const index = next++;
                try {
                    results[index] = await this.#load(entries[index]);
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

    async #load(entry) {
        if (entry.sample) {
            entry.sample.pins++;
            return entry.sample;
        }
        let raw;
        try {
            raw = await this.#loader(entry.definition);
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
        const bytes = sampleBytes(sample);
        if (this.#cachedBytes + bytes <= this.#options.cacheMemory) {
            sample.cached = true;
            entry.sample = sample;
            entry.bytes = bytes;
            this.#cachedBytes += bytes;
        }
        return sample;
    }
}
