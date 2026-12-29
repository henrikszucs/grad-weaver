// Values between the host and a "cuda" device's buffers, through pinned staging memory
// (memory.js), so that copies run on the stream asynchronously. A write puts the values, in the
// type the device stores their dtype in (../dtypes.js), into staging memory and queues a copy
// from there; a read queues a copy into staging memory, and once its submit's event has passed
// takes the values from there into the dtype's typed array. Staging memory is given back once its
// copy has run.

import { getDType } from "../../../core/dtype/index.js";
import { layoutOf } from "../dtypes.js";
import { hostMemory } from "./memory.js";

// Staging memory: blocks of 32 MiB, a larger transfer a block of its own.
const STAGING_BLOCK = 32 * 2 ** 20;

export class Transfers {
    #cu;
    #stream;
    #uploads;
    #downloads;
    // Reads queued since the last submit: { range, dtype, count, resolve, reject }.
    #reads = [];

    /** `context` is { driver, resource } of the device; `stream`, its Stream (stream.js). */
    constructor(context, stream) {
        this.#cu = context.driver.cu;
        this.#stream = stream;
        this.#uploads = hostMemory(context, STAGING_BLOCK, true);
        this.#downloads = hostMemory(context, STAGING_BLOCK, false);
    }

    /** Queues a write of host values of a dtype (its typed array) into a buffer (a range). */
    write(buffer, values, dtype) {
        const { array, encode } = layoutOf(dtype);
        // bfloat16 in 16 bits takes its values' top halves (encode() of the layout).
        const stored = encode ? encode(values) : (values.constructor === array ? values : new array(values));
        const bytes = new Uint8Array(stored.buffer, stored.byteOffset, stored.byteLength);
        const staging = this.#uploads.allocate(bytes.byteLength);
        staging.mapped.set(bytes);
        this.#stream.hold(() => this.#uploads.release(staging));
        this.#stream.check(this.#cu.copyToDevice(buffer.address, staging.address, BigInt(bytes.byteLength), this.#stream.handle), "cuMemcpyHtoDAsync_v2");
    }

    /**
     * Queues a read of `count` values of a dtype from a buffer: resolves to them once it has run;
     * with `codes`, a dtype held as the codes the host packs it in (bfloat16's top halves) to those,
     * as bytes, which a result takes as they are (core/runtime/executable/device-run.js).
     * Rejects where its submit fails or its work is given up, which the caller has from the submit
     * or the failure already: the rejection is marked handled, so that a caller that stops there
     * (a step that fails, or whose resource is removed) leaves none unhandled, which would end a
     * Node.js process (as "webgpu"'s reads, device/reads.js there).
     */
    read(buffer, dtype, count, codes = false) {
        const { bytes } = layoutOf(dtype);
        const range = this.#downloads.allocate(count * bytes);
        try {
            this.#stream.check(this.#cu.copyToHost(range.address, buffer.address, BigInt(count * bytes), this.#stream.handle), "cuMemcpyDtoHAsync_v2");
        } catch (error) {
            this.#downloads.release(range);
            throw error;
        }
        const values = new Promise((resolve, reject) => {
            this.#reads.push({ range, dtype, count, codes, resolve, reject });
        });
        values.catch(() => {});
        return values;
    }

    /** The reads queued since the last submit, which finish() resolves once they have run. */
    take() {
        return this.#reads.splice(0);
    }

    // Resolves reads (take()'s) from their staging memory, and gives it back.
    finish(reads) {
        for (const { range, dtype, count, codes, resolve } of reads) {
            const layout = layoutOf(dtype);
            const held = new layout.array(range.mapped.slice(0, count * layout.bytes).buffer);
            this.#downloads.release(range);
            if (codes && layout.codes) {
                resolve(layout.codes(held));
                continue;
            }
            const stored = layout.decode ? layout.decode(held) : held;
            // Into the dtype's own typed array: a bool held as a byte comes back as a Uint8Array.
            const { array } = getDType(dtype);
            resolve(stored.constructor === array ? stored : new array(stored));
        }
    }

    // Rejects reads (take()'s, or those queued since the last submit) with `error`. Their copies
    // are queued already: their staging memory is given back once the work so far has run.
    fail(reads, error) {
        for (const { range, reject } of reads) {
            this.#stream.hold(() => this.#downloads.release(range));
            reject(error);
        }
    }

    abandon(error) {
        this.fail(this.take(), error);
    }

    destroy() {
        this.#uploads.destroy();
        this.#downloads.destroy();
    }
}
