// Dataset: turns data definitions into batches. See "Inputs and data" in
// docs/plans/core-architecture.md.
//
// A dataset holds *definitions* (anything: a file name, an object, ...) and a *loader* that
// turns one definition into one sample { x, y }, without a batch dimension. Samples are
// loaded when a batch needs them, and stacked into tensors with a leading batch dimension.

import { getDType } from "../core/dtype.js";
import { formatShape, sameShape, sizeOf } from "../core/graph/shape.js";
import { Random } from "../core/random.js";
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

// Stacks the k-th tensor of every sample into one tensor with a leading batch dimension.
function stack(samples, part, index) {
    const first = samples[0][part][index];
    const size = sizeOf(first.shape);
    const firstValues = first[VALUES];
    const values = new firstValues.constructor(size * samples.length);
    samples.forEach((sample, position) => {
        const tensor = sample[part][index];
        if (!tensor || !sameShape(tensor.shape, first.shape) || tensor.dtype !== first.dtype) {
            throw new RangeError(`Samples of one dataset must have the same shapes and dtypes, but "${part}" has ${formatShape(first.shape)} ${first.dtype} and ${tensor ? `${formatShape(tensor.shape)} ${tensor.dtype}` : "nothing"}.`);
        }
        values.set(position === 0 ? firstValues : tensor[VALUES], position * size);
    });
    return new Tensor(values, [samples.length, ...first.shape], { "dtype": first.dtype });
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
        const { seed = 0, cacheMemory = 0, batch = 1, shuffle = false, dropRemainder = false, concurrency = 1 } = options;
        if (!Number.isInteger(seed)) {
            throw new TypeError("Dataset option \"seed\" must be an integer.");
        }
        if (!(cacheMemory >= 0)) {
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
     * The choice follows the seed. The new dataset has the same loader and options.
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
    dispose() {
        for (const entry of this.#entries) {
            if (entry.sample) {
                disposeSample(entry.sample);
                entry.sample = null;
                entry.bytes = 0;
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
            const loaded = await this.#loadAll(entries);
            const samples = loaded.map((item) => item.sample);
            try {
                const x = samples[0].x.map((_, index) => stack(samples, "x", index));
                const y = samples[0].y.map((_, index) => stack(samples, "y", index));
                yield {
                    x,
                    y,
                    "size": samples.length,
                    "dispose": () => [...x, ...y].forEach((tensor) => tensor.dispose())
                };
            } finally {
                // Samples that did not fit the cache are only needed until they are stacked.
                loaded.filter((item) => !item.cached).forEach((item) => disposeSample(item.sample));
            }
        }
    }

    // Loads the samples of some entries, at most `concurrency` at a time, in their order.
    async #loadAll(entries) {
        const results = new Array(entries.length);
        let next = 0;
        const worker = async () => {
            while (next < entries.length) {
                const index = next++;
                results[index] = await this.#load(entries[index]);
            }
        };
        const workers = Array.from({ "length": Math.min(this.#options.concurrency, entries.length) }, worker);
        try {
            await Promise.all(workers);
        } catch (error) {
            // Wait for the other loader calls to settle, then free what they produced.
            await Promise.allSettled(workers);
            results.filter((item) => item && !item.cached).forEach((item) => disposeSample(item.sample));
            throw error;
        }
        return results;
    }

    async #load(entry) {
        if (entry.sample) {
            return { "sample": entry.sample, "cached": true };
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
        const sample = { "x": tensorList(raw.x, "x", entry.definition), "y": tensorList(raw.y, "y", entry.definition) };
        const bytes = sampleBytes(sample);
        if (this.#cachedBytes + bytes <= this.#options.cacheMemory) {
            entry.sample = sample;
            entry.bytes = bytes;
            this.#cachedBytes += bytes;
            return { sample, "cached": true };
        }
        return { sample, "cached": false };
    }
}
