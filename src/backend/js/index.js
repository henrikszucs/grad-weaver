// The "js" backend: runs on the CPU in plain JavaScript. It is the default backend, and its
// reference kernels are what every other backend is tested against. This module is the backend
// (see "Backend interface" in docs/plans/core-architecture.md): its device (device.js), its
// kernel generator (emit.js) and its kernels (kernels/), which importing it registers.

import { registerGenerator } from "../kernels.js";
import { JsDevice } from "./device.js";
import { canEmit, canGenerate, emitElementwise } from "./emit.js";
import "./kernels/index.js";
import { ThreadPool } from "./threads/pool.js";

export default {
    "name": "js",
    "interfaceVersion": 1,
    async isAvailable() {
        return true;
    },
    /**
     * - options: { threads }: how many threads compute the device's steps (default 1). The
     *   heaviest kernels share their work with threads - 1 workers, on shared memory.
     */
    async createDevice({ resource, options = {} }) {
        const threads = options?.threads ?? 1;
        if (!Number.isInteger(threads) || threads < 1) {
            throw new TypeError(`The "threads" option of the "js" backend must be a whole number of at least 1, not ${JSON.stringify(threads)}.`);
        }
        return new JsDevice(resource, threads > 1 ? await ThreadPool.create(threads - 1) : null);
    }
};

// Fused element-wise groups become generated JavaScript (see emit.js).
registerGenerator("js", { canGenerate, canEmit, "emit": emitElementwise });
