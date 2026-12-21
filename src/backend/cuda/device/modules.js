// Modules of PTX on a "cuda" device: each compiled by the driver's JIT (cuModuleLoadDataEx) once a
// source, its error log in the CudaError where the driver refuses it; their kernels by name; and
// launches of them on the device's stream: of PTX written by hand with 64-bit parameters, or of a
// "vulkan" kernel's SPIR-V written as PTX (../ptx/), its push constants its one parameter. The driver keeps compiled PTX on disk itself (its
// ComputeCache), so a second run compiles little. The device's context must be current
// (context.js).

import { cell } from "../driver/index.js";
import { CudaError } from "../driver/results.js";
import { writePtx } from "../ptx/index.js";
import { Timing } from "./timing.js";

// CUjit_option values (cuda.h): where the JIT writes its errors, and how many bytes it may.
const ERROR_LOG_BUFFER = 5;
const ERROR_LOG_BUFFER_SIZE = 6;
const LOG_BYTES = 8192;

// A string as C takes it: its UTF-8 bytes and a NUL, in memory of their own.
function cString(text) {
    const encoded = new TextEncoder().encode(text);
    const bytes = cell(Uint8Array, encoded.length + 1);
    bytes.set(encoded);
    return bytes;
}

export class Modules {
    #cu;
    #pointerOf;
    // source -> { handle, kernels: Map(name -> CUfunction) }
    #modules = new Map();
    #timing = null;

    /** `context` is { driver } of the device. */
    constructor({ driver: { cu, pointerOf } }) {
        this.#cu = cu;
        this.#pointerOf = pointerOf;
    }

    /**
     * The kernel of a SPIR-V module, written as PTX for `target`: { kernel, block } for dispatch();
     * `occupancy`, where the kernel asks for it, the blocks a multiprocessor should fit (writePtx()).
     */
    pipeline(words, target, occupancy = null) {
        const { ptx, workgroupSize } = writePtx(words, target, occupancy);
        return { "kernel": this.kernel(ptx, "main"), "block": workgroupSize };
    }

    /**
     * Queues a run of a pipeline over a grid of workgroups on `stream`, its push constants bytes:
     * held with the stream's launches (launches.js); launched at once, timed, for a tool's
     * `timing` where there is one (timing.js).
     */
    dispatch(stream, { kernel, block }, constants, grid, timing = null) {
        if (timing === null) {
            stream.launches.hold(kernel, block, grid, constants);
        } else {
            this.#timing ??= new Timing(this.#cu);
            this.#timing.around(stream, timing, () => stream.launches.now(stream.handle, kernel, block, grid, constants));
        }
    }

    /** The kernel `name` of the module of PTX `source`, compiled once: a CUfunction for launch(). */
    kernel(source, name) {
        const module = this.#modules.get(source) ?? this.#load(source);
        let found = module.kernels.get(name);
        if (found === undefined) {
            const handle = cell(BigUint64Array);
            const result = this.#cu.kernel(handle, module.handle, cString(name));
            if (result !== 0) {
                throw new CudaError("cuModuleGetFunction", result, `the module has no kernel ${name}`);
            }
            [found] = handle;
            module.kernels.set(name, found);
        }
        return found;
    }

    /**
     * Queues a launch of a kernel on `stream` (stream.js) over a grid of blocks of threads, its
     * parameters 64-bit values (bigints), with `shared` bytes of dynamic shared memory.
     */
    launch(stream, kernel, grid, block, parameters, shared) {
        const values = cell(BigUint64Array, Math.max(parameters.length, 1));
        values.set(parameters);
        // cuLaunchKernel takes the address of each parameter's value.
        const base = this.#pointerOf(values);
        const pointers = cell(BigUint64Array, values.length);
        pointers.forEach((_, k) => {
            pointers[k] = base + BigInt(8 * k);
        });
        stream.check(this.#cu.launch(kernel, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared, stream.handle, this.#pointerOf(pointers), 0n), "cuLaunchKernel");
    }

    #load(source) {
        const log = cell(Uint8Array, LOG_BYTES);
        const options = cell(Int32Array, 2);
        options.set([ERROR_LOG_BUFFER, ERROR_LOG_BUFFER_SIZE]);
        // The options' values are pointer-sized: the log's address, then its size itself.
        const values = cell(BigUint64Array, 2);
        values.set([this.#pointerOf(log), BigInt(LOG_BYTES)]);
        const handle = cell(BigUint64Array);
        const result = this.#cu.loadModule(handle, cString(source), 2, options, values);
        if (result !== 0) {
            const end = log.indexOf(0);
            throw new CudaError("cuModuleLoadDataEx", result, new TextDecoder().decode(log.subarray(0, end === -1 ? LOG_BYTES : end)).trim());
        }
        const module = { "handle": handle[0], "kernels": new Map() };
        this.#modules.set(source, module);
        return module;
    }

    destroy() {
        this.#timing?.destroy();
        for (const { handle } of this.#modules.values()) {
            this.#cu.unloadModule(handle);
        }
        this.#modules.clear();
    }
}
