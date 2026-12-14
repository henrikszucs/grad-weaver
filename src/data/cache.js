// The cache of a Dataset (`cacheMemory`; the plan: docs/plans/done/2026-12-03-cache-memory.md): the
// samples it keeps, and where. A budget of host memory and one of GPU memory (per GPU resource),
// each counted as the place really allocates the samples' tensors (tensor[BYTES]). A new sample is
// kept on the GPU of the model that trains on the dataset (the pass's `target`) while that budget
// lasts, moved there from the host; then on the host while that budget lasts; else not kept, and
// loaded again when next needed. A sample the loader put on a GPU stays there while that GPU's
// budget lasts, else it is read back to the host's.

import { sizeOf } from "../core/graph/shape.js";
import { requireOptions } from "../core/options.js";
import { BYTES, PLACE } from "../core/tensor/index.js";
import { bytesOf } from "./memory-size.js";

// `cacheMemory` as { host, gpu, remote } bytes: one size for each place, or each its own. `remote`
// is what samples may take on each other instance a model trains on (model/remote/rows.js).
export function cacheLimits(option) {
    const name = "Dataset option \"cacheMemory\"";
    if (option !== null && typeof option === "object" && !Array.isArray(option)) {
        requireOptions(option, ["host", "gpu", "remote"], name);
        return Object.fromEntries(["host", "gpu", "remote"].map((place) => [place, bytesOf(option[place] ?? 0, `${name}'s "${place}"`)]));
    }
    const bytes = bytesOf(option, name);
    return { "host": bytes, "gpu": bytes, "remote": bytes };
}

const tensorsOf = (sample) => [...sample.x, ...sample.y];

// The device that holds every tensor of a sample; null where one is on the host, or they are on
// several devices.
function deviceOf(sample) {
    const devices = new Set(tensorsOf(sample).map((tensor) => tensor[PLACE]?.device ?? null));
    return devices.size === 1 ? [...devices][0] : null;
}

// The bytes a sample's tensors take where they are.
const bytesOfSample = (sample) => tensorsOf(sample).reduce((sum, tensor) => sum + tensor[BYTES], 0);

// Copies of a sample's tensors on `resource` ("host", or a GPU's id): { x, y }. If one cannot be
// made, those made are freed, after every copy has ended.
async function copies(sample, resource) {
    const outcomes = await Promise.allSettled(tensorsOf(sample).map((tensor) => tensor.to(resource)));
    const failed = outcomes.find((outcome) => outcome.status === "rejected");
    if (failed) {
        outcomes.forEach((outcome) => outcome.value?.dispose());
        throw failed.reason;
    }
    const made = outcomes.map((outcome) => outcome.value);
    return { "x": made.slice(0, sample.x.length), "y": made.slice(sample.x.length) };
}

export class SampleCache {
    #limits;
    // Bytes kept on the host, and on each GPU device (device -> bytes).
    #host = 0;
    #gpu = new Map();

    constructor(limits) {
        this.#limits = limits;
    }

    // False for a kept sample whose GPU resource is gone: it is to be dropped and loaded again.
    usable({ place }) {
        return place === "host" || place.alive !== false;
    }

    /**
     * Where to keep a new sample, which `admit()` moves there: resolves to { sample, place,
     * bytes }, the sample to use (its tensors where they are kept, the others disposed), and
     * where it is kept, "host" or a device, with its bytes, which the cache counts from now on;
     * place null where it is not kept. `target`: { resource, device } of the model's GPU, or null.
     */
    async admit(sample, target) {
        const device = deviceOf(sample);
        if (device !== null && this.#take(device, bytesOfSample(sample))) {
            return { sample, "place": device, "bytes": bytesOfSample(sample) };
        }
        const onHost = tensorsOf(sample).every((tensor) => tensor.resource === "host");
        if (onHost && target !== null && this.#limits.gpu > 0) {
            const moved = await this.#move(sample, target);
            if (moved !== null) {
                return moved;
            }
        }
        if (this.#limits.host === 0) {
            return { sample, "place": null, "bytes": 0 };
        }
        const host = onHost ? sample : await this.#toHost(sample);
        const bytes = bytesOfSample(host);
        return this.#take("host", bytes) ? { "sample": host, "place": "host", bytes } : { "sample": host, "place": null, "bytes": 0 };
    }

    // Counts a kept sample's bytes at its place, whatever the budget (split() hands them over).
    keep(place, bytes) {
        this.release(place, -bytes);
    }

    // Stops counting a kept sample's bytes.
    release(place, bytes) {
        if (place === "host") {
            this.#host -= bytes;
        } else if (place !== null) {
            this.#gpu.set(place, (this.#gpu.get(place) ?? 0) - bytes);
        }
    }

    // Counts `bytes` at `place` if its budget has room for them: true if it did.
    #take(place, bytes) {
        const [used, limit] = place === "host" ? [this.#host, this.#limits.host] : [this.#gpu.get(place) ?? 0, this.#limits.gpu];
        if (used + bytes > limit) {
            return false;
        }
        if (place === "host") {
            this.#host += bytes;
        } else {
            this.#gpu.set(place, used + bytes);
        }
        return true;
    }

    // Moves a host sample to the GPU of `target` where its budget has room: the bytes the device's
    // byteLength() gives are taken before the move (loads run side by side), and settled to what
    // it allocated after; where those do not fit after all, the copies go. Resolves to admit()'s
    // result, or null.
    async #move(sample, { resource, device }) {
        const tensors = tensorsOf(sample);
        if (!tensors.every((tensor) => device.canStore(tensor.dtype))) {
            return null;
        }
        const reserved = tensors.reduce((sum, tensor) => sum + device.byteLength(tensor.dtype, Math.max(sizeOf(tensor.shape), 1)), 0);
        if (!this.#take(device, reserved)) {
            return null;
        }
        let moved;
        try {
            moved = await copies(sample, resource);
        } catch (error) {
            this.release(device, reserved);
            throw error;
        }
        const bytes = bytesOfSample(moved);
        this.release(device, reserved);
        if (!this.#take(device, bytes)) {
            tensorsOf(moved).forEach((tensor) => tensor.dispose());
            return null;
        }
        tensors.forEach((tensor) => tensor.dispose());
        return { "sample": { ...sample, ...moved }, "place": device, bytes };
    }

    // A sample with its tensors read back to the host, the GPU's disposed.
    async #toHost(sample) {
        const back = await copies(sample, "host");
        tensorsOf(sample).forEach((tensor) => tensor.dispose());
        return { ...sample, ...back };
    }
}

