// The "webgpu" backend: runs on a GPU through WebGPU, which adapters.js finds. This is the backend
// module (see "Backend interface" in docs/plans/2026-11-27-core-architecture.md, and Phases 1 and 2
// of docs/plans/2026-11-27-desktop-gpu-acceleration.md): it creates devices (device/) and loads the
// kernels (kernels/). How the GPU holds each dtype is in dtypes.js; what runs on the GPU and what on
// the host is decided by core/compiler/placement.js.

// The ops must exist before kernels can be registered for them, and the host work of a step
// on this device runs on the "js" backend's kernels.
import "../../ops/definitions/index.js";
import "../js/index.js";
import { adapterFor, findGPU, listAdapters, nameOf, openGlAdapter } from "./adapters.js";
import { WebGpuDevice } from "./device/index.js";
import { packedVariables } from "./device/packed.js";
import { isSoftware } from "./device/target.js";
import "./kernels/index.js";
import { requireCapable } from "./probe.js";

// Optional WebGPU features the backend uses when the adapter has them. "shader-f16" lets the
// device store float16, fp8 and fp4 in 16 bits instead of 32; "subgroups" lets attention run by
// tiles, whose invocations share values by shuffles (shaders/attention-tiles.js).
const OPTIONAL_FEATURES = ["shader-f16", "subgroups"];

// The limits a device gets as its adapter has them, not the defaults: fused kernels bind many
// buffers, tensors can be larger than the default binding size, and attention by tiles takes more
// workgroup memory than the default 16 KB (heads of 64: 30 KB). In compatibility mode (OpenGL) the
// defaults are also below the workgroups that the kernels use.
const LIMITS = ["maxBufferSize", "maxStorageBufferBindingSize", "maxStorageBuffersPerShaderStage", "maxComputeWorkgroupStorageSize"];
const WORKGROUP_LIMITS = ["maxComputeInvocationsPerWorkgroup", "maxComputeWorkgroupSizeX", "maxComputeWorkgroupSizeY", "maxComputeWorkgroupSizeZ"];

export default {
    "name": "webgpu",
    "interfaceVersion": 1,
    // With an `api` of its own among a resource's `options`, what WebGPU finds by default says
    // nothing: createDevice() looks there, and says what is missing.
    // "auto" passes over an adapter that runs on the CPU, where "wasm" is faster, as it does over
    // WebGL's software renderers; asked by name, it runs.
    async isAvailable({ options, auto = false } = {}) {
        if (options?.api !== undefined) {
            return true;
        }
        const gpu = await findGPU();
        if (!gpu) {
            return false;
        }
        try {
            const adapter = await gpu.requestAdapter();
            return adapter !== null && !(auto && isSoftware(adapter.info));
        } catch {
            return false;
        }
    },
    // The GPUs it offers here (gw.backend.listDevices(), see adapters.js).
    listDevices() {
        return listAdapters();
    },
    /**
     * - device:  the GPU: an index into listDevices(), or a name (adapters.js); default: the
     *            high-performance one. Or the application's own GPUDevice, with the features and
     *            limits it was made with, which the device computes on and leaves open
     * - options: { features }: the optional WebGPU features to use, of those the backend knows
     *            ("shader-f16", "subgroups"). Default: each one the adapter (or the GPUDevice)
     *            has. And { api }: "opengl" reaches the GPU through OpenGL (adapters.js);
     *            default: what Dawn or the browser chooses
     * A device that calculates below what the backend needs is refused (probe.js).
     */
    async createDevice({ resource, device, options = {} }) {
        const wanted = options?.features ?? OPTIONAL_FEATURES;
        if (!Array.isArray(wanted) || wanted.some((feature) => !OPTIONAL_FEATURES.includes(feature))) {
            throw new TypeError(`The "features" option of the "webgpu" backend must be an array of: ${OPTIONAL_FEATURES.join(", ")}.`);
        }
        const api = options?.api;
        if (api !== undefined && (api !== "opengl" || typeof device === "object")) {
            throw new TypeError("The \"api\" option of the \"webgpu\" backend must be \"opengl\", for a GPU that it opens itself.");
        }
        if (device !== null && typeof device === "object") {
            // Told apart by what it has, not by instanceof, which fails across realms.
            if (typeof device.createBuffer !== "function" || typeof device.queue !== "object" || device.queue === null) {
                throw new TypeError("The \"device\" option of the \"webgpu\" backend is the index or the name of a GPU (gw.backend.listDevices(\"webgpu\")), or the application's GPUDevice.");
            }
            const name = device.adapterInfo ? nameOf(device.adapterInfo) : "GPU";
            const given = new WebGpuDevice(resource, device, wanted.filter((feature) => device.features.has(feature)), name, { "own": false });
            given.packed = packedVariables(given);
            await requireCapable(given, resource, false);
            return given;
        }
        const { adapter, name } = api === "opengl" ? await openGlAdapter(device) : await adapterFor(device);
        const features = wanted.filter((feature) => adapter.features.has(feature));
        const limits = api === "opengl" ? [...LIMITS, ...WORKGROUP_LIMITS] : LIMITS;
        const gpuDevice = await adapter.requestDevice({
            "requiredFeatures": features,
            "requiredLimits": Object.fromEntries(limits.map((limit) => [limit, adapter.limits[limit]]))
        });
        const created = new WebGpuDevice(resource, gpuDevice, features, name, { "subgroupSize": adapter.info?.subgroupMinSize, "software": isSoftware(adapter.info) });
        created.packed = packedVariables(created);
        await requireCapable(created, resource, true);
        return created;
    }
};
