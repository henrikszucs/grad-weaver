// Which commands of a Vulkan device need a barrier before them (commands.js): one that reads memory
// that a command since the last barrier wrote, or writes memory that one read or wrote, as Dawn
// does for WebGPU. A command says what it touches as ranges { buffer, start, end } (a VkBuffer and
// bytes: a device buffer's `range`, memory.js); one that does not say gets a barrier, and so does
// the one after it, and so does the first of each command buffer, which follows the work of
// earlier submits. Commands without a hazard between them run side by side, but for large
// dispatches, which run alone. A barrier orders what the device records between a submit's start
// and its barrier to the host: dispatches (the compute stage, their storage reads and writes through
// buffer addresses) and copies (the transfer stage); earlier submits' work is in its first scope by
// submission order. Barriers of all commands and all memory took the GPU 1.9 µs more each on the
// RTX 3090 (shakespeare's training step, 158 barriers: 1.873 ms of the GPU's time to 1.569;
// docs/plans/done/2026-12-22-vulkan-time-between-kernels.md, step 2).

import { COMPUTE_SHADER, SHADER_READ, SHADER_WRITE, TRANSFER, TRANSFER_READ, TRANSFER_WRITE } from "../driver/flags.js";

// The stages a barrier waits for and holds back: those of what the device records between them.
const STAGES = COMPUTE_SHADER | TRANSFER;
// The writes it makes available, and the accesses it makes them visible to.
const WRITES = SHADER_WRITE | TRANSFER_WRITE;
const ACCESSES = SHADER_READ | SHADER_WRITE | TRANSFER_READ | TRANSFER_WRITE;

// The workgroups of a dispatch that runs alone, after a barrier, wherever there is work before it.
const LARGE_DISPATCH = 128;

const overlaps = (a, b) => a.buffer === b.buffer && a.start < b.end && b.start < a.end;

export class Hazards {
    #vk;
    // The barrier's VkMemoryBarrier, made once, by its address (the FFI's fast path).
    #barrier;
    #barrierAddress;
    #reads = [];
    #writes = [];
    // True where the next command needs a barrier whatever it touches.
    #unknown = true;

    constructor({ driver }) {
        this.#vk = driver.vk;
        this.#barrier = driver.structure("VkMemoryBarrier", { "srcAccessMask": WRITES, "dstAccessMask": ACCESSES });
        this.#barrierAddress = driver.pointerOf(this.#barrier.bytes);
    }

    // Records a barrier into `commandBuffer` before a command touching `access` where it needs one:
    // true if it did.
    before(commandBuffer, access, workgroups) {
        const needed = this.needsBarrier(access, workgroups);
        if (needed) {
            this.place(commandBuffer);
        }
        this.note(access);
        return needed;
    }

    // Records a barrier into `commandBuffer`.
    place(commandBuffer) {
        this.#vk.vkCmdPipelineBarrier(commandBuffer, STAGES, STAGES, 0, 1, this.#barrierAddress, 0, null, 0, null);
        this.barrier();
    }

    /**
     * True if a command touching `access` ({ reads, writes }, or undefined) needs a barrier first;
     * `workgroups`, a dispatch's.
     */
    needsBarrier(access, workgroups = 0) {
        if (this.#unknown || access === undefined) {
            return true;
        }
        // A large dispatch runs alone: two that fill the GPU each only compete for its memory (they
        // made ResNet-50's step 4% slower; small ones side by side made Shakespeare's 7% faster).
        if (workgroups >= LARGE_DISPATCH && (this.#reads.length > 0 || this.#writes.length > 0)) {
            return true;
        }
        return access.reads.some((range) => this.#writes.some((written) => overlaps(range, written)))
            || access.writes.some((range) => this.#writes.some((written) => overlaps(range, written)) || this.#reads.some((read) => overlaps(range, read)));
    }

    // A barrier was recorded: nothing before it is pending.
    barrier() {
        this.#reads = [];
        this.#writes = [];
        this.#unknown = false;
    }

    // A command touching `access` was recorded.
    note(access) {
        if (access === undefined) {
            this.#unknown = true;
            return;
        }
        this.#reads.push(...access.reads);
        this.#writes.push(...access.writes);
    }

    // A new command buffer: its first command follows earlier submits' work.
    reset() {
        this.barrier();
        this.#unknown = true;
    }
}
