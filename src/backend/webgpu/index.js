// The "webgpu" backend: runs on a GPU through WebGPU, which gpu.js finds. This is the backend
// module (see "Backend interface" in docs/plans/2026-11-27-core-architecture.md, and Phases 1 and 2
// of docs/plans/2026-11-27-desktop-gpu-acceleration.md): it creates devices (device/) and loads the
// kernels (kernels/). How the GPU holds each dtype is in dtypes/; what runs on the GPU and what on
// the host is decided by core/compiler/placement.js.

import { notImplemented } from "../../errors.js";
// The ops must exist before kernels can be registered for them, and the host work of a step
// on this device runs on the "js" backend's kernels.
import "../../ops/definitions/index.js";
import "../js/index.js";
import { WebGpuDevice } from "./device/index.js";
import { findGPU } from "./gpu.js";
import "./kernels/index.js";

// Optional WebGPU features the backend uses when the adapter has them. "shader-f16" lets the
// device store float16, fp8 and fp4 in 16 bits instead of 32.
const OPTIONAL_FEATURES = ["shader-f16"];

export default {
    "name": "webgpu",
    "interfaceVersion": 1,
    async isAvailable() {
        const gpu = await findGPU();
        if (!gpu) {
            return false;
        }
        try {
            return (await gpu.requestAdapter()) !== null;
        } catch {
            return false;
        }
    },
    /**
     * - device:  choosing a GPU is not implemented yet
     * - options: { features }: the optional WebGPU features to use, of those the backend knows
     *            ("shader-f16"). Default: each one the adapter has.
     */
    async createDevice({ resource, device, options = {} }) {
        if (device !== undefined) {
            throw notImplemented("Choosing a GPU with the \"device\" option of the \"webgpu\" backend");
        }
        const wanted = options?.features ?? OPTIONAL_FEATURES;
        if (!Array.isArray(wanted) || wanted.some((feature) => !OPTIONAL_FEATURES.includes(feature))) {
            throw new TypeError(`The "features" option of the "webgpu" backend must be an array of: ${OPTIONAL_FEATURES.join(", ")}.`);
        }
        const gpu = await findGPU();
        const adapter = await gpu?.requestAdapter({ "powerPreference": "high-performance" });
        if (!adapter) {
            throw new Error("WebGPU has no GPU to offer in this runtime.");
        }
        const features = wanted.filter((feature) => adapter.features.has(feature));
        // The adapter's own limits, not the defaults: fused kernels bind many buffers, and
        // tensors can be larger than the default binding size.
        const { limits } = adapter;
        const gpuDevice = await adapter.requestDevice({
            "requiredFeatures": features,
            "requiredLimits": {
                "maxBufferSize": limits.maxBufferSize,
                "maxStorageBufferBindingSize": limits.maxStorageBufferBindingSize,
                "maxStorageBuffersPerShaderStage": limits.maxStorageBuffersPerShaderStage
            }
        });
        return new WebGpuDevice(resource, gpuDevice, features);
    }
};
