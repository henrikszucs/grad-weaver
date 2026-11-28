// The "js" backend: runs on the CPU in plain JavaScript. It is the default backend, and its
// reference kernels are what every other backend is tested against. This module is the backend
// (see "Backend interface" in docs/plans/core-architecture.md): its device (device.js), its
// kernel generator (emit.js) and its kernels (kernels/), which importing it registers.

import { registerGenerator } from "../kernels.js";
import { JsDevice } from "./device.js";
import { canEmit, canGenerate, emitElementwise } from "./emit.js";
import "./kernels/index.js";

export default {
    "name": "js",
    "interfaceVersion": 1,
    async isAvailable() {
        return true;
    },
    async createDevice({ resource }) {
        return new JsDevice(resource);
    }
};

// Fused element-wise groups become generated JavaScript (see emit.js).
registerGenerator("js", { canGenerate, canEmit, "emit": emitElementwise });
