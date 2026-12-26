// What the backend needs to know of a physical device: its name and vendor, its Vulkan version,
// the limits kernels are made for, the float controls (NaN, the infinities, -0 and subnormals kept
// exactly), its features (those the backend needs, and the optional ones: float64, float16, 8- and
// 16-bit storage, and the matrix units through VK_KHR_cooperative_matrix and VK_KHR_shader_bfloat16,
// with work on each element of a matrix and conversions between their uses through
// VK_NV_cooperative_matrix2),
// its queue family for compute, and its memory types.

// Vendors by their PCI ids (and Mesa's own, for lavapipe), named as WebGPU names them.
const VENDORS = new Map([[0x10de, "nvidia"], [0x1002, "amd"], [0x8086, "intel"], [0x106b, "apple"], [0x13b5, "arm"], [0x5143, "qualcomm"], [0x1414, "microsoft"], [0x10005, "mesa"]]);

// The features a device needs: 64-bit integers (buffer addresses are 64-bit), buffer device
// addresses (kernels reach buffers by them) and timeline semaphores (submits are waited on by them).
export const REQUIRED = ["int64", "bufferDeviceAddress", "timelineSemaphore"];

const QUEUE_COMPUTE = 0x2;
const STAGE_COMPUTE = 0x20;
const SUBGROUP_SHUFFLE = 0x10;

/** The device extensions each optional feature needs beside Vulkan 1.3 (open.js enables them). */
export const EXTENSIONS = {
    "cooperativeMatrix": ["VK_KHR_cooperative_matrix"], "bfloat16": ["VK_KHR_shader_bfloat16"], "bfloat16Matrix": ["VK_KHR_cooperative_matrix", "VK_KHR_shader_bfloat16"],
    "matrixElements": ["VK_KHR_cooperative_matrix", "VK_NV_cooperative_matrix2"]
};

/** What `handle`, a physical device, is: see the file's comment. Read once, when Vulkan starts. */
export function describe(driver, handle) {
    const { vk, structure } = driver;
    const base = structure("VkPhysicalDeviceProperties2");
    vk.vkGetPhysicalDeviceProperties2(handle, base.bytes);
    const apiVersion = base.get("properties.apiVersion");
    const name = base.text("properties.deviceName");
    const found = { handle, name, "vendor": VENDORS.get(base.get("properties.vendorID")) ?? "", "type": base.get("properties.deviceType"), apiVersion };
    if (apiVersion < ((1 << 22) | (3 << 12))) {
        // Older than Vulkan 1.3, which the structures below need: it is not listed (instance.js).
        return found;
    }
    const properties = propertiesOf(driver, handle);
    return { ...found, ...properties, "features": featuresOf(driver, handle, properties.subgroupSize === 32 && properties.shuffles), ...queuesAndMemoryOf(driver, handle) };
}

function propertiesOf({ vk, structure }, handle) {
    const maintenance4 = structure("VkPhysicalDeviceMaintenance4Properties");
    const maintenance3 = structure("VkPhysicalDeviceMaintenance3Properties", { "pNext": maintenance4 });
    const floats = structure("VkPhysicalDeviceFloatControlsProperties", { "pNext": maintenance3 });
    const driverInfo = structure("VkPhysicalDeviceDriverProperties", { "pNext": floats });
    const subgroup = structure("VkPhysicalDeviceSubgroupProperties", { "pNext": driverInfo });
    const properties = structure("VkPhysicalDeviceProperties2", { "pNext": subgroup });
    vk.vkGetPhysicalDeviceProperties2(handle, properties.bytes);
    const limit = (name) => properties.get(`properties.limits.${name}`);
    const byWidth = (name) => Object.fromEntries([16, 32, 64].map((bits) => [bits, floats.get(`${name}Float${bits}`) === 1]));
    return {
        "driver": `${driverInfo.text("driverName")} ${driverInfo.text("driverInfo")}`.trim(),
        "limits": Object.freeze({
            "maxPushConstantsSize": limit("maxPushConstantsSize"),
            "maxComputeSharedMemorySize": limit("maxComputeSharedMemorySize"),
            "maxComputeWorkGroupCount": limit("maxComputeWorkGroupCount"),
            "maxComputeWorkGroupInvocations": limit("maxComputeWorkGroupInvocations"),
            "maxComputeWorkGroupSize": limit("maxComputeWorkGroupSize"),
            "maxMemoryAllocationCount": limit("maxMemoryAllocationCount"),
            "timestampPeriod": limit("timestampPeriod"),
            "maxMemoryAllocationSize": maintenance3.get("maxMemoryAllocationSize"),
            "maxBufferSize": maintenance4.get("maxBufferSize")
        }),
        "subgroupSize": subgroup.get("subgroupSize"),
        // Whether compute shaders' subgroups can shuffle (VK_SUBGROUP_FEATURE_SHUFFLE_BIT).
        "shuffles": (subgroup.get("supportedStages") & STAGE_COMPUTE) !== 0 && (subgroup.get("supportedOperations") & SUBGROUP_SHUFFLE) !== 0,
        "signedZeroInfNanPreserve": byWidth("shaderSignedZeroInfNanPreserve"),
        "denormPreserve": byWidth("shaderDenormPreserve")
    };
}

// The features of a device, by the backend's names; `missing`, the REQUIRED ones it lacks. The
// matrix units' only with subgroups of 32 invocations that shuffle (`subgroups`), which the kernels
// on them are written for (NVIDIA's warps; kernels/matrix-product.js, attention-matrices.js).
function featuresOf({ vk, structure }, handle, subgroups) {
    const extensions = extensionsOf({ vk, structure }, handle);
    // The extensions' structures are chained only where the device has them.
    const matrix = extensions.has("VK_KHR_cooperative_matrix") && subgroups ? structure("VkPhysicalDeviceCooperativeMatrixFeaturesKHR") : null;
    const matrix2 = extensions.has("VK_NV_cooperative_matrix2") && matrix !== null ? structure("VkPhysicalDeviceCooperativeMatrix2FeaturesNV", { "pNext": matrix }) : null;
    const bfloat16 = extensions.has("VK_KHR_shader_bfloat16") ? structure("VkPhysicalDeviceShaderBfloat16FeaturesKHR", { "pNext": matrix2 ?? matrix }) : null;
    const v13 = structure("VkPhysicalDeviceVulkan13Features", { "pNext": bfloat16 ?? matrix2 ?? matrix });
    const v12 = structure("VkPhysicalDeviceVulkan12Features", { "pNext": v13 });
    const v11 = structure("VkPhysicalDeviceVulkan11Features", { "pNext": v12 });
    const features = structure("VkPhysicalDeviceFeatures2", { "pNext": v11 });
    vk.vkGetPhysicalDeviceFeatures2(handle, features.bytes);
    const has = (struct, name) => struct.get(name) === 1;
    const storage16 = has(v11, "storageBuffer16BitAccess");
    // Vulkan's memory model, which SPV_KHR_cooperative_matrix asks of a module of matrices
    // (wgsl/index.js); Vulkan 1.3 has it.
    const memoryModel = has(v12, "vulkanMemoryModel") && has(v12, "vulkanMemoryModelDeviceScope");
    const units = matrix !== null && memoryModel && has(matrix, "cooperativeMatrix");
    const found = {
        "int64": has(features, "features.shaderInt64"),
        "bufferDeviceAddress": has(v12, "bufferDeviceAddress"),
        "timelineSemaphore": has(v12, "timelineSemaphore"),
        "float64": has(features, "features.shaderFloat64"),
        "float16": storage16 && has(v12, "shaderFloat16"),
        "int16": storage16 && has(features, "features.shaderInt16"),
        "int8": has(v12, "storageBuffer8BitAccess") && has(v12, "shaderInt8"),
        // Matrices of 16-bit floats, which the products take (their buffers held as 16 bits).
        "cooperativeMatrix": storage16 && has(v12, "shaderFloat16") && units,
        "bfloat16": storage16 && bfloat16 !== null && has(bfloat16, "shaderBFloat16Type"),
        "bfloat16Matrix": storage16 && units && bfloat16 !== null && has(bfloat16, "shaderBFloat16Type") && has(bfloat16, "shaderBFloat16CooperativeMatrix"),
        // A function of each element of a matrix, its row and its column; sums converted to an
        // operand; rows of sums reduced.
        "matrixElements": matrix2 !== null && units && ["cooperativeMatrixPerElementOperations", "cooperativeMatrixConversions", "cooperativeMatrixReductions"].every((name) => has(matrix2, name))
    };
    return Object.freeze({ ...found, "missing": REQUIRED.filter((name) => !found[name]) });
}

// The names of the device's extensions.
function extensionsOf({ vk, structure }, handle) {
    const count = new Uint32Array(new ArrayBuffer(4));
    vk.vkEnumerateDeviceExtensionProperties(handle, null, count, null);
    const properties = structure("VkExtensionProperties", {}, Math.max(count[0], 1));
    vk.vkEnumerateDeviceExtensionProperties(handle, null, count, properties.bytes);
    return new Set(Array.from({ "length": count[0] }, (_, index) => properties.text("extensionName", index)));
}

// The first queue family that computes, and the memory types and heaps.
function queuesAndMemoryOf({ vk, structure }, handle) {
    const count = new Uint32Array(new ArrayBuffer(4));
    vk.vkGetPhysicalDeviceQueueFamilyProperties(handle, count, null);
    const families = structure("VkQueueFamilyProperties", {}, count[0]);
    vk.vkGetPhysicalDeviceQueueFamilyProperties(handle, count, families.bytes);
    let family = -1;
    for (let index = 0; index < count[0] && family === -1; index++) {
        if (families.get("queueFlags", index) & QUEUE_COMPUTE) {
            family = index;
        }
    }
    const memory = structure("VkPhysicalDeviceMemoryProperties");
    vk.vkGetPhysicalDeviceMemoryProperties(handle, memory.bytes);
    const memoryTypes = Array.from({ "length": memory.get("memoryTypeCount") }, (_, index) => Object.freeze({
        "flags": memory.get(`memoryTypes[${index}].propertyFlags`),
        "heap": memory.get(`memoryTypes[${index}].heapIndex`)
    }));
    const heaps = Array.from({ "length": memory.get("memoryHeapCount") }, (_, index) => Object.freeze({
        "size": memory.get(`memoryHeaps[${index}].size`),
        "flags": memory.get(`memoryHeaps[${index}].flags`)
    }));
    return { family, memoryTypes, heaps };
}
