// What the devices of the CPU backends share ("js" here, "wasm" in ../wasm/device.js): host memory,
// which kernels read as typed arrays, and the pool of worker threads (threads/pool.js) that
// computes their steps with the calling thread, or none. See the device contract in
// ../interface.js.

import { ResourceLostError } from "../../errors.js";

export class CpuDevice {
    // Kernels read and write host memory directly (see core/runtime/executable/host-plan.js).
    hostMemory = true;
    features = new Set();
    // The worker threads that share the heaviest kernels' work with the calling thread, or null.
    pool;
    #resource;

    constructor(resource, pool = null) {
        this.#resource = resource;
        this.pool = pool;
    }

    // The id of the device's resource, for its errors.
    get resource() {
        return this.#resource;
    }

    // The threads that compute the device's steps.
    get threads() {
        return this.pool?.threads ?? 1;
    }

    // The thread indices of its jobs, for scratch memory of each thread's own (see ThreadPool).
    get slots() {
        return this.pool?.slots ?? 1;
    }

    // True if its steps return Promises: its pool's workers compute, and the calling thread waits
    // for them asynchronously (see threads/pool.js).
    get asynchronous() {
        return this.pool?.asynchronous ?? false;
    }

    // Kernels run at once on the CPU, so there is nothing to send.
    async submit() {}

    // The error of a device that was removed.
    removed() {
        return new ResourceLostError(this.#resource, "it was removed");
    }

    // Ends the pool: the jobs it still has fail as the device's removal.
    destroy() {
        this.pool?.destroy(this.removed());
        this.pool = null;
    }
}
