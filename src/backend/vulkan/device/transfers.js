// Values between the host and a Vulkan device's buffers, through staging memory: host-visible
// blocks (memory.js), mapped once. A write puts the values, in the type the device stores their
// dtype in (../dtypes.js), into staging memory and records a copy from there; a read records a
// copy into staging memory, and once that has run (the GPU's word after it, waits.js) takes the
// values from there into the dtype's typed array. Staging memory is given back once its copy has
// run, for work recorded after, which runs after it; a block that a read leaves empty is
// destroyed only once Vulkan's semaphore says its submit has run, as Vulkan requires.

import { getDType } from "../../../core/dtype/index.js";
import { layoutOf } from "../dtypes.js";
import { Blocks, DEVICE_LOCAL, HOST_CACHED, HOST_COHERENT, HOST_VISIBLE } from "./memory.js";

// Staging memory: blocks of 32 MiB, a larger transfer a block of its own.
const STAGING_BLOCK = 32 * 2 ** 20;

export class Transfers {
    #commands;
    #target;
    #uploads;
    #downloads;
    // Reads recorded since the last submit: { range, dtype, count, resolve, reject }.
    #reads = [];

    constructor(context, commands, target) {
        this.#commands = commands;
        this.#target = target;
        // Uploads in memory the host writes and the GPU reads once; downloads in memory the host
        // reads, cached where the device has it. Both in the host's memory rather than the
        // GPU's where the device has both (a GPU's own host-visible memory is for buffers).
        this.#uploads = new Blocks(context, { "required": HOST_VISIBLE | HOST_COHERENT, "avoided": DEVICE_LOCAL | HOST_CACHED, "mapped": true, "spare": true }, STAGING_BLOCK);
        this.#downloads = new Blocks(context, { "required": HOST_VISIBLE | HOST_COHERENT, "preferred": HOST_CACHED, "avoided": DEVICE_LOCAL, "mapped": true, "spare": true }, STAGING_BLOCK, (release) => commands.afterWork(release));
    }

    /** Records a write of host values of a dtype (its typed array) into a buffer (a range). */
    write(buffer, values, dtype) {
        const { array, encode } = layoutOf(dtype, this.#target);
        // bfloat16 in 16 bits takes its values' top halves (encode() of ../dtypes.js).
        const stored = encode ? encode(values) : (values.constructor === array ? values : new array(values));
        const bytes = new Uint8Array(stored.buffer, stored.byteOffset, stored.byteLength);
        const staging = this.#uploads.allocate(bytes.byteLength);
        staging.mapped.set(bytes);
        this.#commands.copy(staging.block.buffer, staging.offset, buffer.block.buffer, buffer.offset, bytes.byteLength);
        this.#commands.hold(() => this.#uploads.release(staging));
    }

    /**
     * Records a read of `count` values of a dtype from a buffer: resolves to them once it has run;
     * with `codes`, a dtype held as the codes the host packs it in (bfloat16's top halves) to those,
     * as bytes, which a result takes as they are (core/runtime/executable/device-run.js).
     * Rejects where its submit fails or its work is given up, which the caller has from the submit
     * or the failure already: the rejection is marked handled, so that a caller that stops there
     * (a step that fails, or whose resource is removed) leaves none unhandled, which would end a
     * Node.js process (as "webgpu"'s reads, device/reads.js there).
     */
    read(buffer, dtype, count, codes = false) {
        const { bytes } = layoutOf(dtype, this.#target);
        const range = this.#downloads.allocate(count * bytes);
        this.#commands.copy(buffer.block.buffer, buffer.offset, range.block.buffer, range.offset, count * bytes);
        const values = new Promise((resolve, reject) => {
            this.#reads.push({ range, dtype, count, codes, resolve, reject });
        });
        values.catch(() => {});
        return values;
    }

    /** The reads recorded since the last submit, which finish() resolves once it has run. */
    take() {
        return this.#reads.splice(0);
    }

    // Resolves reads (take()'s) from their staging memory, and gives it back.
    finish(reads) {
        for (const { range, dtype, count, codes, resolve } of reads) {
            const layout = layoutOf(dtype, this.#target);
            const held = new layout.array(range.mapped.slice(0, count * layout.bytes).buffer);
            this.#downloads.release(range);
            if (codes && layout.codes) {
                resolve(layout.codes(held));
                continue;
            }
            const stored = layout.decode ? layout.decode(held) : held;
            // Into the dtype's own typed array: an int8 held as an int32 comes back as an int8.
            const { array } = getDType(dtype);
            resolve(stored.constructor === array ? stored : new array(stored));
        }
    }

    // Rejects reads (take()'s, or those recorded since the last submit) with `error`.
    fail(reads, error) {
        for (const { range, reject } of reads) {
            this.#downloads.release(range);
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
