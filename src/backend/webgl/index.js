// The "webgl2" and "webgl" backends: the GPU through WebGL 2 and WebGL 1, for browsers without
// WebGPU (Phase 1b of docs/plans/2026-11-27-desktop-gpu-acceleration.md, designed in
// docs/plans/2026-12-01-webgl-backends.md). Both are made here from one description and share the
// rest of this folder: the context (context.js), the device (device/), the shaders in GLSL ES 3.00
// and 1.00 (glsl/, shaders/) and the kernels (kernels/). What runs on the GPU and what on the host
// is decided by core/compiler/placement.js.

import { notImplemented } from "../../errors.js";
// The ops must exist before kernels can be registered for them, and the host work of a step on
// these devices runs on the "js" backend's kernels.
import "../../ops/definitions/index.js";
import "../js/index.js";
import { openContext, probeContext } from "./context.js";
import { WebGlDevice } from "./device/index.js";
import "./kernels/index.js";

function backendOf(name, version) {
    return {
        name,
        "interfaceVersion": 1,
        // "auto" passes over a software renderer, where "wasm" is faster; asked by name, it runs.
        async isAvailable({ auto = false } = {}) {
            const { available, software } = probeContext(version);
            return available && !(auto && software);
        },
        /**
         * - device:  choosing a GPU is not implemented yet
         * - options: { drawBuffers }: the most outputs one draw writes (default: as many as the
         *            context can), which tests lower to cover WebGL 1 without WEBGL_draw_buffers
         */
        async createDevice({ resource, device, options = {} }) {
            if (device !== undefined) {
                throw notImplemented(`Choosing a GPU with the "device" option of the "${name}" backend`);
            }
            const extra = Object.keys(options ?? {}).filter((key) => key !== "drawBuffers");
            const { drawBuffers = Infinity } = options ?? {};
            if (extra.length > 0 || !(drawBuffers === Infinity || (Number.isInteger(drawBuffers) && drawBuffers >= 1))) {
                throw new TypeError(`The options of the "${name}" backend are { drawBuffers }, a whole number of at least 1.`);
            }
            const context = openContext(version);
            if (context === null) {
                throw new Error(`WebGL ${version} with what the "${name}" backend needs is not available in this runtime.`);
            }
            return new WebGlDevice(resource, context, { drawBuffers });
        }
    };
}

export const webgl2 = backendOf("webgl2", 2);
export const webgl = backendOf("webgl", 1);
