// The "vulkan" backend: runs on a GPU through Vulkan, reached from JavaScript by the runtime's FFI
// (driver/), with no addon. This is the backend module (backend/interface.js); the plan is
// docs/plans/2026-12-15-vulkan-backend.md. The device (device/), with its memory, transfers and
// submits; the probe, whose shader the SPIR-V builder writes (spirv/); and the kernels (kernels/):
// the element-wise ops' and their fused groups', and those of the "webgpu" backend's shaders and
// list for the others, WGSL that the backend's compiler turns into SPIR-V (wgsl/). "auto" takes it
// first on the GPUs it was measured faster on (device/instance.js).

// The ops must exist before kernels can be registered for them, and the host work of a step
// on this device runs on the "js" backend's kernels.
import "../../ops/definitions/index.js";
import "../js/index.js";
import { VulkanDevice } from "./device/index.js";
import { packedVariables } from "./device/packed.js";
import { listPhysicalDevices, openInstance, physicalDeviceFor, takenByAuto } from "./device/instance.js";
import { OPTIONAL_FEATURES, openDevice } from "./device/open.js";
import "./kernels/index.js";
import { requireCapable } from "./probe.js";

export default {
    "name": "vulkan",
    "interfaceVersion": 1,
    // True where Vulkan 1.3 has a GPU here; for "auto", where that GPU is of a vendor the backend
    // was measured faster on than "webgpu" (takenByAuto()).
    async isAvailable({ auto = false } = {}) {
        const vulkan = await openInstance();
        return !vulkan.missing && vulkan.devices.length > 0 && (!auto || takenByAuto(vulkan.devices));
    },
    // The GPUs Vulkan offers here (gw.backend.listDevices()): discrete ones first, software last.
    listDevices() {
        return listPhysicalDevices();
    },
    /**
     * - device:  the GPU: an index into listDevices(), or a name; default: the first listed
     * - options: { features }: the optional features to use, of those the backend knows
     *            ("float64", "float16", "int16", "int8", "cooperativeMatrix", "bfloat16",
     *            "bfloat16Matrix"); default: each one the GPU has. Without
     *            one, its dtypes are held as WebGPU holds them (dtypes.js)
     * A device that calculates below what the backend needs is refused (probe.js).
     */
    async createDevice({ resource, device, options = {} }) {
        const wanted = options?.features ?? OPTIONAL_FEATURES;
        if (!Array.isArray(wanted) || wanted.some((feature) => !OPTIONAL_FEATURES.includes(feature))) {
            throw new TypeError(`The "features" option of the "vulkan" backend must be an array of: ${OPTIONAL_FEATURES.join(", ")}.`);
        }
        if (device !== undefined && typeof device !== "number" && typeof device !== "string") {
            throw new TypeError("The \"device\" option of the \"vulkan\" backend is the index or the name of a GPU (gw.backend.listDevices(\"vulkan\")).");
        }
        const { vulkan, physical } = await physicalDeviceFor(device);
        const opened = openDevice(vulkan.driver, physical, wanted);
        let created;
        try {
            created = new VulkanDevice({ "driver": vulkan.driver, "instance": vulkan.instance, "device": opened.device, physical, resource }, opened.features);
        } catch (error) {
            vulkan.driver.vk.vkDestroyDevice(opened.device, null);
            throw error;
        }
        await requireCapable(created, resource);
        // A quantized file's int4 codes in 4 bits (step 10 of the hardening plan).
        created.packed = packedVariables(created);
        return created;
    }
};
