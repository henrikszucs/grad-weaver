// Runs of a Vulkan device's dispatches, recorded once and replayed
// (docs/plans/done/2026-12-22-vulkan-time-between-kernels.md, step 4). The dispatches queued between two
// other commands (a copy, a submit) are held as they come and recorded when their run ends: into
// the command buffer being recorded the first time a run is seen, into a secondary command buffer
// of its own the second time, and from then on only executed from there (vkCmdExecuteCommands), as
// "cuda" sends runs of launches it has seen before as one CUDA graph (../../cuda/device/launches.js).
// Runs are the same where their pipelines, grids, push constants (the buffers' addresses) and the
// ranges they touch are, as a plan's dispatches are each time it runs: a hash of them finds the
// run, a comparison makes sure. A secondary command buffer holds the barriers between its run's
// dispatches, placed as hazards.js places them after a barrier; the command buffer that executes
// it has one before it where the run's dispatches before its first barrier touch what is pending
// there, and what is pending after it is what its dispatches after its last barrier touch.

import { BIND_POINT_COMPUTE, SECONDARY, SIMULTANEOUS_USE, STAGE_COMPUTE } from "../driver/flags.js";
import { owned } from "../driver/layouts.js";
import { Hazards } from "./hazards.js";

// The fewest dispatches of a run replayed, and the most runs remembered.
const FEWEST = 2;
const REMEMBERED = 32;

// FNV-1a, over 32-bit words.
const START = 2166136261;
const hashed = (hash, word) => Math.imul(hash ^ word, 16777619) >>> 0;

const sameRanges = (a, b) => a === b || (a.length === b.length && a.every((range, k) => range.buffer === b[k].buffer && range.start === b[k].start && range.end === b[k].end));
const sameAccess = (a, b) => a === b || (a !== undefined && b !== undefined && sameRanges(a.reads, b.reads) && sameRanges(a.writes, b.writes));
const sameBytes = (a, b) => a === b || (a.byteLength === b.byteLength && a.every((byte, k) => byte === b[k]));
const sameDispatch = (a, b) => a.handle === b.handle && a.x === b.x && a.y === b.y && a.z === b.z && sameBytes(a.constants, b.constants) && sameAccess(a.access, b.access);

export class Replays {
    #context;
    #pool;
    #hold;
    // The barriers in a secondary command buffer, placed after a barrier.
    #hazards;
    // A secondary command buffer's VkCommandBufferBeginInfo, made once.
    #begin;
    // Push constants (ArrayBuffers of their own, which do not move) -> their address (the FFI's
    // fast path, where a typed array's is looked up at each call), and -> their bytes' hash.
    #addresses = new WeakMap();
    #hashes = new WeakMap();
    // The held dispatches { handle, constants, x, y, z, workgroups, access }, and their hash.
    #held = [];
    #hash = START;
    // Pipelines' numbers, for the hash.
    #ids = new Map();
    // Runs seen before, by hash, the most recently used last: { held, secondary }, secondary null
    // until the run is seen again, then { handles, address, barriers, prefix, suffix } (its handle
    // in `handles`), or false where Vulkan would not make one.
    #known = new Map();

    /**
     * `pool`: the device's command pool, which a secondary command buffer is made from;
     * `hold(release)`: calls release() once the work recorded so far has run (commands.js).
     */
    constructor(context, pool, hold) {
        this.#context = context;
        this.#pool = pool;
        this.#hold = hold;
        this.#hazards = new Hazards(context);
        const { structure } = context.driver;
        this.#begin = structure("VkCommandBufferBeginInfo", { "flags": SIMULTANEOUS_USE, "pInheritanceInfo": structure("VkCommandBufferInheritanceInfo") });
    }

    /** Holds a dispatch, as commands.js's dispatch() takes it. */
    hold(handle, constants, [x, y, z], access) {
        this.#held.push({ handle, constants, x, y, z, "workgroups": x * y * z, access });
        if (!this.#ids.has(handle)) {
            this.#ids.set(handle, this.#ids.size + 1);
        }
        this.#hash = hashed(hashed(hashed(hashed(hashed(this.#hash, this.#ids.get(handle)), x), y), z), this.#hashOf(constants));
    }

    /**
     * Records the held dispatches into `commandBuffer`, with the barriers that `hazards` (the
     * command buffer's) asks for, `bound` the pipeline bound there (null where none is known);
     * returns the pipeline bound after them. Where a tool times the dispatches, each is recorded
     * between `stamps` (timestamps.js), with `label`, and none is replayed.
     */
    send(commandBuffer, hazards, bound, stamps = null, label = null) {
        const held = this.#held;
        const hash = this.#hash;
        this.#held = [];
        this.#hash = START;
        if (held.length < FEWEST || stamps !== null) {
            return this.#record(commandBuffer, held, hazards, bound, stamps, label).bound;
        }
        const known = this.#known.get(hash);
        if (known === undefined || known.held.length !== held.length || !known.held.every((dispatch, k) => sameDispatch(dispatch, held[k]))) {
            this.#remember(hash, held);
            return this.#record(commandBuffer, held, hazards, bound).bound;
        }
        this.#known.delete(hash);
        this.#known.set(hash, known);
        known.secondary ??= this.#secondaryOf(known.held);
        if (known.secondary === false) {
            return this.#record(commandBuffer, held, hazards, bound).bound;
        }
        const { address, barriers, prefix, suffix } = known.secondary;
        if (prefix.some(({ access, workgroups }) => hazards.needsBarrier(access, workgroups))) {
            hazards.place(commandBuffer);
        }
        this.#context.driver.vk.vkCmdExecuteCommands(commandBuffer, 1, address);
        if (barriers > 0) {
            hazards.barrier();
        }
        suffix.forEach(({ access }) => hazards.note(access));
        // What a secondary command buffer binds is not bound after it.
        return null;
    }

    /** Forgets the held dispatches (work given up: commands.js's discard()); keeps the runs. */
    discard() {
        this.#held = [];
        this.#hash = START;
    }

    /** Forgets the runs too, as the device goes: its command pool frees their command buffers. */
    destroy() {
        this.discard();
        this.#known.clear();
    }

    // Records `dispatches` into `commandBuffer` (send()); returns { bound, barriers, first, last }:
    // the pipeline bound after them, and the barriers recorded, the first before dispatches[first]
    // and the last before dispatches[last] (-1 where there is none).
    #record(commandBuffer, dispatches, hazards, bound, stamps = null, label = null) {
        const { vk } = this.#context.driver;
        let barriers = 0;
        let first = -1;
        let last = -1;
        for (let k = 0; k < dispatches.length; k++) {
            const { handle: { pipeline, layout }, constants, x, y, z, workgroups, access } = dispatches[k];
            if (hazards.before(commandBuffer, access, workgroups)) {
                barriers += 1;
                first = first < 0 ? k : first;
                last = k;
            }
            const timed = stamps?.before(commandBuffer) ?? false;
            if (bound !== pipeline) {
                vk.vkCmdBindPipeline(commandBuffer, BIND_POINT_COMPUTE, pipeline);
                bound = pipeline;
            }
            vk.vkCmdPushConstants(commandBuffer, layout, STAGE_COMPUTE, 0, constants.byteLength, this.#addressOf(constants));
            vk.vkCmdDispatch(commandBuffer, x, y, z);
            if (timed) {
                stamps.after(commandBuffer, label);
            }
        }
        return { bound, barriers, first, last };
    }

    // A secondary command buffer that holds `dispatches`, a run seen again (#known's `secondary`),
    // or false where Vulkan would not make one.
    #secondaryOf(dispatches) {
        const { driver: { vk, structure, pointerOf }, device } = this.#context;
        const handles = owned(BigUint64Array, [0n]);
        if (vk.vkAllocateCommandBuffers(device, structure("VkCommandBufferAllocateInfo", { "commandPool": this.#pool, "level": SECONDARY, "commandBufferCount": 1 }).bytes, handles) < 0) {
            return false;
        }
        const [handle] = handles;
        const begun = vk.vkBeginCommandBuffer(handle, this.#begin.bytes) >= 0;
        this.#hazards.barrier();
        const { barriers, first, last } = begun ? this.#record(handle, dispatches, this.#hazards, null) : {};
        if (!begun || vk.vkEndCommandBuffer(handle) < 0) {
            vk.vkFreeCommandBuffers(device, this.#pool, 1, handles);
            return false;
        }
        const prefix = dispatches.slice(0, first < 0 ? dispatches.length : first);
        return { handles, "address": pointerOf(handles), barriers, prefix, "suffix": dispatches.slice(Math.max(last, 0)) };
    }

    #remember(hash, held) {
        if (this.#known.has(hash)) {
            this.#forget(hash);
        } else if (this.#known.size >= REMEMBERED) {
            this.#forget(this.#known.keys().next().value);
        }
        this.#known.set(hash, { held, "secondary": null });
    }

    // Forgets a run; its secondary command buffer is freed once the work that may execute it has run.
    #forget(hash) {
        const { secondary } = this.#known.get(hash);
        this.#known.delete(hash);
        if (secondary) {
            const { driver: { vk }, device } = this.#context;
            this.#hold(() => vk.vkFreeCommandBuffers(device, this.#pool, 1, secondary.handles));
        }
    }

    #addressOf(constants) {
        let address = this.#addresses.get(constants);
        if (address === undefined) {
            address = this.#context.driver.pointerOf(constants);
            this.#addresses.set(constants, address);
        }
        return address;
    }

    #hashOf(constants) {
        let hash = this.#hashes.get(constants);
        if (hash === undefined) {
            hash = START;
            for (let k = 0; k < constants.length; k++) {
                hash = hashed(hash, constants[k]);
            }
            this.#hashes.set(constants, hash);
        }
        return hash;
    }
}
