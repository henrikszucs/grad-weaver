// The samples a Dataset loads, { x: [Tensor], y: [Tensor], weight, pins, cached }: checking what the
// loader returned, and its lifetime (what the cache keeps is cache.js's).

import { Tensor } from "../core/tensor/index.js";

// A sample part (x or y) as an array of tensors.
function tensorList(value, part, definition) {
    const list = Array.isArray(value) ? value : [value];
    if (list.length === 0 || !list.every((item) => item instanceof Tensor)) {
        throw new TypeError(`The loader must return { x, y } where each is a Tensor or an array of Tensors; "${part}" is not (definition: ${describe(definition)}).`);
    }
    return list;
}

// A sample's weight: a number of 0 or more, or null where the loader gave none.
function weightOf({ weight = null }, definition) {
    if (weight !== null && !(typeof weight === "number" && weight >= 0 && Number.isFinite(Math.fround(weight)))) {
        throw new TypeError(`The loader must return a number of 0 or more as a sample's "weight", but it is ${String(weight)} (definition: ${describe(definition)}).`);
    }
    return weight;
}

/**
 * The sample of what a loader returned for a definition: { x, y, weight, pins: 1, cached: false }
 * (`y` empty where the loader gave none: a model with phases has no targets). The
 * dataset owns what the loader returned, also when it cannot use it: its tensors are then freed.
 */
export function sampleOf(raw, definition) {
    if (raw === null || typeof raw !== "object") {
        throw new TypeError(`The loader must return { x, y }, but returned ${String(raw)} (definition: ${describe(definition)}).`);
    }
    try {
        return { "x": tensorList(raw.x, "x", definition), "y": raw.y === undefined ? [] : tensorList(raw.y, "y", definition), "weight": weightOf(raw, definition), "pins": 1, "cached": false };
    } catch (error) {
        [raw.x, raw.y].flat().forEach((item) => {
            if (item instanceof Tensor) {
                item.dispose();
            }
        });
        throw error;
    }
}

// A definition as text for an error message: its JSON, cut at 200 characters, or String() of
// it where JSON has nothing to say (undefined, a function, a symbol) or cannot say it (a
// BigInt, an object that refers to itself).
export function describe(definition) {
    let text;
    try {
        text = JSON.stringify(definition);
    } catch {
        text = undefined;
    }
    if (text === undefined) {
        return String(definition);
    }
    return text.length > 200 ? `${text.slice(0, 200)}...` : text;
}

export function disposeSample(sample) {
    [...sample.x, ...sample.y].forEach((tensor) => tensor.dispose());
}

// A sample is used by the cache and by every batch that is being built from it. It is
// disposed when the last of them lets go: `pins` counts the batches, `cached` is the cache.
export function unpin(sample) {
    sample.pins--;
    if (sample.pins === 0 && !sample.cached) {
        disposeSample(sample);
    }
}

/**
 * Loads the samples of `entries` with `load(entry)`, at most `concurrency` at a time, in their
 * order; each is pinned for the caller, who unpins it when done. After a failure the loader is not
 * called for the entries left, and what was loaded is unpinned once the calls running have ended.
 */
export async function loadAll(entries, concurrency, load) {
    const results = new Array(entries.length);
    let next = 0;
    let failed = false;
    const worker = async () => {
        while (next < entries.length && !failed) {
            const index = next++;
            try {
                results[index] = await load(entries[index]);
            } catch (error) {
                failed = true;
                throw error;
            }
        }
    };
    const workers = Array.from({ "length": Math.min(concurrency, entries.length) }, worker);
    try {
        await Promise.all(workers);
    } catch (error) {
        await Promise.allSettled(workers);
        results.filter(Boolean).forEach(unpin);
        throw error;
    }
    return results;
}
