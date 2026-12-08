// The "webgl2" and "webgl" backends: the GPU through WebGL 2 and WebGL 1, for browsers without
// WebGPU (Phase 1b of docs/plans/2026-11-27-desktop-gpu-acceleration.md, designed in
// docs/plans/done/2026-12-01-webgl-backends.md). Both are made here from one description and
// share the rest of this folder: the context (context.js), the device (device/), the shaders in
// GLSL ES 3.00 and 1.00 (glsl/, shaders/) and the kernels (kernels/). What runs on the GPU and
// what on the host is decided by core/compiler/placement.js.

import { chooseDevice, noDeviceNamed } from "../devices.js";
// The ops must exist before kernels can be registered for them, and the host work of a step on
// these devices runs on the "js" backend's kernels.
import "../../ops/definitions/index.js";
import "../js/index.js";
import { applicationContext, closeContext, listContexts, openContext, probeContext } from "./context.js";
import { WebGlDevice } from "./device/index.js";
import "./kernels/index.js";
import { requireCapable } from "./probe.js";

function backendOf(name, version) {
    return {
        name,
        "interfaceVersion": 1,
        // "auto" passes over a software renderer, where "wasm" is faster; asked by name, it runs.
        async isAvailable({ auto = false } = {}) {
            const { available, software } = probeContext(version);
            return available && !(auto && software);
        },
        // The GPUs WebGL can be asked for here (gw.backend.listDevices(), see context.js).
        async listDevices() {
            return listContexts(version);
        },
        /**
         * - device:  the GPU: an index into listDevices(), or a name, whose power preference the
         *            context asks for (a request the browser may ignore); default: high-performance.
         *            Or the application's own context of this version, or its canvas
         *            (applicationContext()), which the device computes in and leaves open
         * - options: { drawBuffers }: the most outputs one draw writes (default: as many as the
         *            context can), which tests lower to cover WebGL 1 without WEBGL_draw_buffers;
         *            on "webgl" also { texels }: "floats" or "bytes", what a texel holds (default:
         *            floats where the context renders to float textures, else bytes), which tests
         *            set to cover devices that cannot
         * A device that calculates below what the backend needs is refused (probe.js).
         */
        async createDevice({ resource, device, options = {} }) {
            let powerPreference = "high-performance";
            const given = device !== null && typeof device === "object";
            if (device !== undefined && !given) {
                const listed = listContexts(version);
                const chosen = chooseDevice(listed, device, name);
                if (chosen === null) {
                    throw noDeviceNamed(listed, device, name);
                }
                ({ powerPreference } = chosen);
            }
            const names = version === 1 ? ["drawBuffers", "texels"] : ["drawBuffers"];
            const { drawBuffers = Infinity, texels } = options ?? {};
            if (Object.keys(options ?? {}).some((key) => !names.includes(key))
                || !(drawBuffers === Infinity || (Number.isInteger(drawBuffers) && drawBuffers >= 1))
                || ![undefined, "floats", "bytes"].includes(texels)) {
                throw new TypeError(version === 1
                    ? `The options of the "${name}" backend are { drawBuffers, texels }: drawBuffers a whole number of at least 1, texels "floats" or "bytes".`
                    : `The options of the "${name}" backend are { drawBuffers }, a whole number of at least 1.`);
            }
            const context = given ? applicationContext(device, version) : openContext(version, powerPreference);
            if (context === null) {
                throw new Error(`WebGL ${version} with what the "${name}" backend needs is not available in this runtime.`);
            }
            if (texels === "floats" && !context.rendersFloats) {
                if (context.own) {
                    closeContext(context.gl);
                }
                throw new Error(`This browser's WebGL 1 cannot render to float textures, so the "${name}" backend holds values in bytes: texels "floats" is not available.`);
            }
            const held = version === 2 ? "words" : (texels ?? (context.rendersFloats ? "floats" : "bytes"));
            const created = new WebGlDevice(resource, context, { drawBuffers, "texels": held });
            await requireCapable(created, name, resource, context.own);
            return created;
        }
    };
}

export const webgl2 = backendOf("webgl2", 2);
export const webgl = backendOf("webgl", 1);
