// The context of a "cuda" device: its GPU's primary context (shared with any other CUDA user of
// the process, as CUDA's runtime shares it), retained while the device lives and made current
// before each call into the driver, so that several GPUs take turns on the one thread. A call
// whose result leaves the context unusable (LOST in ../driver/results.js) loses the device; and
// with it CUDA for the rest of the process, which keeps such a fault in every context of it.

import { cell } from "../driver/index.js";
import { check, CudaError, LOST, resultName } from "../driver/results.js";

// The context current on this thread, so that it is set only where it changes.
let current = null;

// Why the process can no longer use CUDA, or null. A kernel's fault (LOST) stays for the rest of
// the process, as CUDA's documentation says: the primary context retained again, or made again by
// cuDevicePrimaryCtxReset, still answers with it (step 5 of the hardening plan).
let processLost = null;

/** Why this process can no longer use CUDA (a fault CUDA reported, and where), or null. */
export const lostInProcess = () => processLost;

/** Records that CUDA reported a fault, `reason`, on resource `resource`: for the rest of the process. */
export function loseProcess(resource, reason) {
    processLost ??= `${reason}, on resource "${resource}", which CUDA keeps for the rest of the process: restart it to use "cuda" again (the other backends go on)`;
}

export class Context {
    driver;
    resource;
    name;
    handle;
    #gpu;
    #onLost;

    /** `onLost(reason)` loses the device. */
    constructor(driver, gpu, resource, onLost) {
        this.driver = driver;
        this.resource = resource;
        this.name = gpu.name;
        this.#gpu = gpu;
        this.#onLost = onLost;
        const handle = cell(BigUint64Array);
        check(driver.cu.retainContext(handle, gpu.handle), "cuDevicePrimaryCtxRetain");
        this.handle = handle[0];
    }

    // Makes the context current where another one is.
    enter() {
        if (current !== this.handle) {
            check(this.driver.cu.setContext(this.handle), "cuCtxSetCurrent");
            current = this.handle;
        }
    }

    /** Runs a call into the driver in the context: a CudaError of a lost context loses the device. */
    call(action) {
        this.enter();
        try {
            return action();
        } catch (error) {
            if (error instanceof CudaError && LOST.has(error.result)) {
                this.#onLost(`CUDA reported ${resultName(error.result)} in ${error.call}: a kernel that ran past Windows' 2 seconds, or one that failed on the GPU`);
            }
            throw error;
        }
    }

    // Lets go of the GPU's primary context.
    release() {
        this.driver.cu.releaseContext(this.#gpu.handle);
        current = null;
    }
}
