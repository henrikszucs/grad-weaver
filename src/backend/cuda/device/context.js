// The context of a "cuda" device: its GPU's primary context (shared with any other CUDA user of
// the process, as CUDA's runtime shares it), retained while the device lives and made current
// before each call into the driver, so that several GPUs take turns on the one thread. A call
// whose result leaves the context unusable (LOST in ../driver/results.js) loses the device.

import { cell } from "../driver/index.js";
import { check, CudaError, LOST } from "../driver/results.js";

// The context current on this thread, so that it is set only where it changes.
let current = null;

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
                this.#onLost(`CUDA reported it in ${error.call}: a kernel that ran past Windows' 2 seconds, or one that failed on the GPU`);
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
