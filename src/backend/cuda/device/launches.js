// The launches of a "cuda" device's kernels (modules.js) on its stream (stream.js), held until the
// stream is used for anything else (its handle asked for: a copy, an event, a launch of PTX written
// by hand, memory given back) and sent then, in order: as one graph where the same launches were
// sent before (CUDA graphs: captured from the stream once, then launched with one call), else one
// by one. A launch costs Windows' driver about 5 µs, and the GPU more between small kernels than
// in a graph: a step of shakespeare's training, 199 launches, took 2.63 ms on "cuda", 2.23 on
// "vulkan" (whose command buffers hold a step's dispatches). Launches are the same where their
// kernels, grids and push constants (the buffers' addresses) are, as a step of a plan's are each
// time it runs: a hash of them finds the graph, and a comparison makes sure.

import { cell } from "../driver/index.js";
import { CUDA_SUCCESS } from "../driver/results.js";
import { PUSH_BYTES } from "./target.js";

// cuStreamBeginCapture's mode: the calls of other threads are not checked while it captures.
const RELAXED = 2;
// The fewest launches sent as a graph, and the most runs of launches remembered.
const FEWEST = 4;
const REMEMBERED = 32;

// FNV-1a, over 32-bit words.
const hashed = (hash, word) => Math.imul(hash ^ word, 16777619) >>> 0;

export class Launches {
    #cu;
    #check;
    // A launch's one parameter is copied from #constants, whose address #parametersAt holds.
    #constants = cell(Uint8Array, PUSH_BYTES);
    #parameters = cell(BigUint64Array, 1);
    #parametersAt;
    // The held launches { kernel, block, grid, from, to }, their push constants words [from, to) of #words.
    #held = [];
    #words = new Uint32Array(1024);
    #bytes = new Uint8Array(this.#words.buffer);
    #used = 0;
    #hash = 2166136261;
    // Kernels' numbers, for the hash.
    #ids = new Map();
    // Runs of launches sent before, by hash: { held, words, exec } (exec: null until a run is
    // sent again, then the graph's, or false where it could not be made).
    #known = new Map();

    /** `cu` and `pointerOf` are the driver's; `check(result, call)` the stream's. */
    constructor(cu, pointerOf, check) {
        this.#cu = cu;
        this.#check = check;
        this.#parameters[0] = pointerOf(this.#constants);
        this.#parametersAt = pointerOf(this.#parameters);
    }

    /** Holds a launch of `kernel` (blocks of `block` threads) over `grid`, its push constants bytes. */
    hold(kernel, block, grid, constants) {
        const count = Math.ceil(constants.byteLength / 4);
        if (this.#used + count > this.#words.length) {
            const grown = new Uint32Array(2 * (this.#used + count));
            grown.set(this.#words.subarray(0, this.#used));
            this.#words = grown;
            this.#bytes = new Uint8Array(grown.buffer);
        }
        const from = this.#used;
        this.#bytes.set(constants, 4 * from);
        this.#bytes.fill(0, 4 * from + constants.byteLength, 4 * (from + count));
        this.#used += count;
        this.#held.push({ kernel, block, grid, from, "to": this.#used });
        if (!this.#ids.has(kernel)) {
            this.#ids.set(kernel, this.#ids.size + 1);
        }
        let hash = hashed(hashed(hashed(hashed(this.#hash, this.#ids.get(kernel)), grid[0]), grid[1]), grid[2]);
        for (let k = from; k < this.#used; k++) {
            hash = hashed(hash, this.#words[k]);
        }
        this.#hash = hash;
    }

    /** Sends the held launches on the stream `handle`. */
    send(handle) {
        if (this.#held.length === 0) {
            return;
        }
        try {
            const known = this.#held.length >= FEWEST ? this.#known.get(this.#hash) : undefined;
            if (known === undefined || !this.#same(known)) {
                if (this.#held.length >= FEWEST) {
                    this.#remember();
                }
                this.#held.forEach((launch) => this.#check(this.#launch(handle, launch), "cuLaunchKernel"));
                return;
            }
            // Most recently used last, so that the oldest is forgotten first.
            this.#known.delete(this.#hash);
            this.#known.set(this.#hash, known);
            known.exec ??= this.#capture(handle);
            if (known.exec === false) {
                this.#held.forEach((launch) => this.#check(this.#launch(handle, launch), "cuLaunchKernel"));
            } else {
                this.#check(this.#cu.launchGraph(known.exec, handle), "cuGraphLaunch");
            }
        } finally {
            this.#held = [];
            this.#used = 0;
            this.#hash = 2166136261;
        }
    }

    /** Sends the held launches, then launches a kernel at once (as hold() takes it). */
    now(handle, kernel, block, grid, constants) {
        this.send(handle);
        this.#constants.set(constants);
        this.#check(this.#cu.launch(kernel, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, handle, this.#parametersAt, 0n), "cuLaunchKernel");
    }

    #launch(handle, { kernel, block, grid, from, to }) {
        this.#constants.set(this.#bytes.subarray(4 * from, 4 * to));
        return this.#cu.launch(kernel, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, handle, this.#parametersAt, 0n);
    }

    // True if the held launches are those of a run sent before.
    #same({ held, words }) {
        if (held.length !== this.#held.length || words.length !== this.#used) {
            return false;
        }
        const now = this.#held;
        if (!held.every((launch, k) => launch.kernel === now[k].kernel && launch.to === now[k].to && launch.grid.every((size, axis) => size === now[k].grid[axis]))) {
            return false;
        }
        for (let k = 0; k < words.length; k++) {
            if (words[k] !== this.#words[k]) {
                return false;
            }
        }
        return true;
    }

    #remember() {
        if (this.#known.size >= REMEMBERED) {
            const [oldest, { exec }] = this.#known.entries().next().value;
            if (exec) {
                this.#cu.destroyGraphExec(exec);
            }
            this.#known.delete(oldest);
        }
        const held = this.#held.map(({ kernel, block, grid, from, to }) => ({ kernel, block, "grid": [...grid], from, to }));
        this.#known.set(this.#hash, { held, "words": this.#words.slice(0, this.#used), "exec": null });
    }

    // The held launches captured from the stream as a graph, made ready to launch: its handle,
    // or false where the driver would not.
    #capture(handle) {
        if (this.#cu.beginCapture(handle, RELAXED) !== CUDA_SUCCESS) {
            return false;
        }
        const launched = this.#held.every((launch) => this.#launch(handle, launch) === CUDA_SUCCESS);
        const graph = cell(BigUint64Array);
        const ended = this.#cu.endCapture(handle, graph) === CUDA_SUCCESS;
        if (!launched || !ended) {
            if (graph[0] !== 0n) {
                this.#cu.destroyGraph(graph[0]);
            }
            return false;
        }
        const exec = cell(BigUint64Array);
        const made = this.#cu.instantiateGraph(exec, graph[0], 0n) === CUDA_SUCCESS;
        this.#cu.destroyGraph(graph[0]);
        return made ? exec[0] : false;
    }

    /** Forgets the held launches, unsent (work given up: the device's abandon()); keeps the graphs. */
    discard() {
        this.#held = [];
        this.#used = 0;
        this.#hash = 2166136261;
    }

    /** Forgets the held launches and destroys the graphs. */
    destroy() {
        this.discard();
        for (const { exec } of this.#known.values()) {
            if (exec) {
                this.#cu.destroyGraphExec(exec);
            }
        }
        this.#known.clear();
    }
}
