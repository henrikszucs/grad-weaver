// What of the "vulkan" backend needs no GPU: the structures' layouts against the Vulkan headers'
// sizes and offsets (vulkan_core.h, on 64-bit Windows and Linux), structures written and read by
// name, the memory type a block takes, how each dtype is held, where "auto" takes the backend and
// what a system without a GPU is told, and the SPIR-V builder's words (checked by spirv-val too
// where the Vulkan SDK has put it on the PATH). The GPU cases are in tests/vulkan/.

import assert from "node:assert/strict";
import { test } from "node:test";
import { cString, layoutOf, memberOf, owned, Structure } from "../../../src/backend/vulkan/driver/layouts.js";
import { check, resultName, VulkanError } from "../../../src/backend/vulkan/driver/results.js";
import { STRUCTURES } from "../../../src/backend/vulkan/driver/structures.js";
import { driverHint, takenByAuto } from "../../../src/backend/vulkan/device/instance.js";
import { memoryTypeFor } from "../../../src/backend/vulkan/device/memory.js";
import { layoutOf as dtypeLayout, nativeDTypes, storageDTypeOf } from "../../../src/backend/vulkan/dtypes.js";
import { probeShader } from "../../../src/backend/vulkan/probe.js";
import { Capability, MAGIC, Op, VERSION_1_6 } from "../../../src/backend/vulkan/spirv/enums.js";
import { SpirvModule, stringWords } from "../../../src/backend/vulkan/spirv/module.js";
import { invalidModules, spirvValSkip } from "./spirv-val.js";

// sizeof() of each structure in the headers.
const SIZES = {
    "VkApplicationInfo": 48, "VkInstanceCreateInfo": 64, "VkDeviceQueueCreateInfo": 40, "VkDeviceCreateInfo": 72,
    "VkQueueFamilyProperties": 24, "VkExtensionProperties": 260, "VkPhysicalDeviceFeatures": 220, "VkPhysicalDeviceFeatures2": 240,
    "VkPhysicalDeviceVulkan11Features": 64, "VkPhysicalDeviceVulkan12Features": 208, "VkPhysicalDeviceVulkan13Features": 80,
    "VkPhysicalDeviceCooperativeMatrixFeaturesKHR": 24, "VkPhysicalDeviceShaderBfloat16FeaturesKHR": 32, "VkPhysicalDeviceCooperativeMatrix2FeaturesNV": 48,
    "VkPhysicalDeviceLimits": 504, "VkPhysicalDeviceSparseProperties": 20, "VkPhysicalDeviceProperties": 824,
    "VkPhysicalDeviceProperties2": 840, "VkPhysicalDeviceSubgroupProperties": 32, "VkPhysicalDeviceDriverProperties": 536,
    "VkPhysicalDeviceFloatControlsProperties": 88, "VkPhysicalDeviceMaintenance3Properties": 32, "VkPhysicalDeviceMaintenance4Properties": 24,
    "VkMemoryType": 8, "VkMemoryHeap": 16, "VkPhysicalDeviceMemoryProperties": 520, "VkBufferCreateInfo": 56, "VkMemoryRequirements": 24,
    "VkMemoryAllocateInfo": 32, "VkMemoryAllocateFlagsInfo": 24, "VkBufferDeviceAddressInfo": 24, "VkShaderModuleCreateInfo": 40,
    "VkPushConstantRange": 12, "VkPipelineLayoutCreateInfo": 48, "VkPipelineShaderStageCreateInfo": 48, "VkComputePipelineCreateInfo": 96,
    "VkCommandPoolCreateInfo": 24, "VkQueryPoolCreateInfo": 32, "VkCommandBufferAllocateInfo": 32, "VkCommandBufferInheritanceInfo": 56, "VkCommandBufferBeginInfo": 32, "VkBufferCopy": 24,
    "VkMemoryBarrier": 24, "VkSemaphoreCreateInfo": 24, "VkSemaphoreTypeCreateInfo": 32, "VkTimelineSemaphoreSubmitInfo": 48, "VkSubmitInfo": 72
};

// offsetof() of members the backend reads or writes, where a mistake would not change a size.
const OFFSETS = [
    ["VkPhysicalDeviceProperties2", "properties.deviceName", 36],
    ["VkPhysicalDeviceProperties2", "properties.limits", 312],
    ["VkPhysicalDeviceProperties2", "properties.limits.maxStorageBufferRange", 340],
    ["VkPhysicalDeviceProperties2", "properties.limits.maxPushConstantsSize", 344],
    ["VkPhysicalDeviceProperties2", "properties.limits.maxComputeWorkGroupCount", 312 + 220],
    ["VkPhysicalDeviceProperties2", "properties.limits.timestampPeriod", 312 + 424],
    ["VkPhysicalDeviceProperties2", "properties.limits.nonCoherentAtomSize", 312 + 496],
    ["VkPhysicalDeviceFeatures2", "features.shaderFloat64", 172],
    ["VkPhysicalDeviceFeatures2", "features.shaderInt64", 176],
    ["VkPhysicalDeviceFeatures2", "features.shaderInt16", 180],
    ["VkPhysicalDeviceVulkan12Features", "storageBuffer8BitAccess", 24],
    ["VkPhysicalDeviceVulkan12Features", "shaderFloat16", 44],
    ["VkPhysicalDeviceVulkan12Features", "shaderInt8", 48],
    ["VkPhysicalDeviceVulkan12Features", "timelineSemaphore", 164],
    ["VkPhysicalDeviceVulkan12Features", "bufferDeviceAddress", 168],
    ["VkPhysicalDeviceFloatControlsProperties", "shaderSignedZeroInfNanPreserveFloat32", 28],
    ["VkPhysicalDeviceMemoryProperties", "memoryTypes[3].heapIndex", 4 + 3 * 8 + 4],
    ["VkPhysicalDeviceMemoryProperties", "memoryHeaps[1].flags", 264 + 16 + 8],
    ["VkComputePipelineCreateInfo", "stage.module", 48],
    ["VkComputePipelineCreateInfo", "layout", 72],
    ["VkComputePipelineCreateInfo", "basePipelineIndex", 88],
    ["VkSubmitInfo", "pCommandBuffers", 48],
    ["VkSubmitInfo", "pSignalSemaphores", 64],
    ["VkTimelineSemaphoreSubmitInfo", "pSignalSemaphoreValues", 40]
];

test("each structure has the size and offsets the Vulkan headers give it", () => {
    assert.deepEqual(Object.keys(SIZES).sort(), Object.keys(STRUCTURES).sort(), "every structure is checked");
    for (const [name, size] of Object.entries(SIZES)) {
        assert.equal(layoutOf(name).size, size, name);
    }
    for (const [name, member, offset] of OFFSETS) {
        assert.equal(memberOf(layoutOf(name), member).offset, offset, `${name}.${member}`);
    }
    assert.throws(() => layoutOf("VkNoSuchThing"), /has no layout of VkNoSuchThing/);
    assert.throws(() => memberOf(layoutOf("VkSubmitInfo"), "pNothing"), /has no member pNothing/);
    assert.throws(() => memberOf(layoutOf("VkPhysicalDeviceMemoryProperties"), "memoryTypes[32].flags"), /has no member/);
});

test("a structure is written and read by its members' names, its sType and those of its members set, what it points to kept", () => {
    const addresses = new Map();
    const pointerOf = (view) => {
        addresses.set(view, addresses.get(view) ?? BigInt(0x1000 * (addresses.size + 1)));
        return addresses.get(view);
    };
    const name = cString("main");
    assert.deepEqual(Array.from(name), [109, 97, 105, 110, 0]);
    const info = new Structure("VkComputePipelineCreateInfo", pointerOf, { "stage.stage": 0x20, "stage.module": 7n, "stage.pName": name, "layout": 9, "basePipelineIndex": -1 });
    assert.equal(info.get("sType"), 29);
    assert.equal(info.get("stage.sType"), 18, "the sType of a member that is a structure");
    assert.equal(info.get("stage.module"), 7n);
    assert.equal(info.get("stage.pName"), addresses.get(name));
    assert.equal(info.get("layout"), 9n);
    assert.equal(info.get("basePipelineIndex"), -1);
    const chained = new Structure("VkMemoryAllocateInfo", pointerOf, { "pNext": info, "allocationSize": 2 ** 40 });
    assert.equal(chained.get("pNext"), addresses.get(info.bytes));
    assert.equal(chained.get("allocationSize"), 2n ** 40n);
    const families = new Structure("VkQueueFamilyProperties", pointerOf, {}, 3);
    families.set("queueFlags", 2, 1).set("minImageTransferGranularity", [1, 2, 3], 2);
    assert.equal(families.bytes.byteLength, 72);
    assert.deepEqual([0, 1, 2].map((index) => families.get("queueFlags", index)), [0, 2, 0]);
    assert.deepEqual(families.get("minImageTransferGranularity", 2), [1, 2, 3]);
    const driver = new Structure("VkPhysicalDeviceDriverProperties", pointerOf);
    driver.bytes.set(new TextEncoder().encode("NVIDIA"), memberOf(driver.layout, "driverName").offset);
    assert.equal(driver.text("driverName"), "NVIDIA");
    const values = owned(BigUint64Array, [5n, 6n]);
    assert.ok(values.byteOffset === 0 && values.buffer.byteLength === 16 && values[1] === 6n);
    assert.throws(() => info.get("stage"), /is a structure/);
});

test("a VkResult that is an error throws a VulkanError that names the call and the result", () => {
    assert.equal(check(0, "vkCreateBuffer"), 0);
    assert.equal(check(5, "vkEnumeratePhysicalDevices"), 5, "VK_INCOMPLETE is not an error");
    assert.throws(() => check(-4, "vkQueueSubmit"), (error) => error instanceof VulkanError && error.result === -4 && /vkQueueSubmit failed with VK_ERROR_DEVICE_LOST/.test(error.message));
    assert.equal(resultName(-123), "VkResult -123");
});

test("a block takes memory of the kind asked for, preferring what is preferred and avoiding what is avoided", () => {
    // The memory types of an RTX 3090 on Windows: none, device-local twice, host-visible, cached,
    // and device-local and host-visible (resizable BAR).
    const types = [0, 1, 1, 6, 14, 7].map((flags) => ({ flags, "heap": 0 }));
    assert.equal(memoryTypeFor(types, 0b111111, { "required": 1, "avoided": 2 }), 1, "device memory: not the host-visible one");
    assert.equal(memoryTypeFor(types, 0b111000, { "required": 1, "avoided": 2 }), 5, "only what the buffer allows");
    assert.equal(memoryTypeFor(types, 0b111111, { "required": 6, "avoided": 1 | 8 }), 3, "uploads: host memory, not cached");
    assert.equal(memoryTypeFor(types, 0b111111, { "required": 6, "preferred": 8, "avoided": 1 }), 4, "downloads: cached");
    assert.equal(memoryTypeFor([{ "flags": 7 | 0x20, "heap": 0 }], 1, { "required": 1 }), -1, "never protected memory");
});

test("each dtype is held in its own width where the device has the feature, widened as on WebGPU where not, float64 only with it", () => {
    const full = { "float64": true, "float16": true, "int16": true, "int8": true };
    const none = { "float64": false, "float16": false, "int16": false, "int8": false };
    const held = (target) => Object.fromEntries(["float64", "float32", "float16", "bfloat16", "fp8_e4m3", "int8", "uint8", "int16", "uint16", "bool", "int4", "float24_e8m15", "int31"].map((dtype) => [dtype, storageDTypeOf(dtype, target)]));
    assert.deepEqual(held(full), {
        "float64": "float64", "float32": "float32", "float16": "float16", "bfloat16": "bfloat16", "fp8_e4m3": "float16", "int8": "int8", "uint8": "uint8",
        "int16": "int16", "uint16": "uint16", "bool": "bool", "int4": "int32", "float24_e8m15": "float64", "int31": null
    });
    assert.deepEqual(held(none), {
        "float64": null, "float32": "float32", "float16": "float32", "bfloat16": "float32", "fp8_e4m3": "float32", "int8": "int32", "uint8": "uint32",
        "int16": "int32", "uint16": "uint32", "bool": "bool", "int4": "int32", "float24_e8m15": null, "int31": null
    });
    assert.equal(dtypeLayout("bool", full).bytes, 1);
    assert.equal(dtypeLayout("bool", none).bytes, 4);
    // What each is calculated in, and rounded to after: narrow integers in 32 bits, float16 in f32.
    const calculated = (dtype, target) => [dtypeLayout(dtype, target).storage, dtypeLayout(dtype, target).compute, dtypeLayout(dtype, target).rounding?.kind ?? null];
    assert.deepEqual(calculated("int8", full), ["i8", "i32", "wrap"]);
    assert.deepEqual(calculated("int8", none), ["i32", "i32", "wrap"]);
    assert.deepEqual(calculated("uint16", full), ["u16", "u32", "wrap"]);
    assert.deepEqual(calculated("float16", full), ["f16", "f32", "float"]);
    // bfloat16 in 16 bits with 16-bit storage: the top halves of float32s, as u16 words.
    assert.deepEqual(calculated("bfloat16", full), ["u16", "f32", "float"]);
    assert.deepEqual(calculated("bfloat16", none), ["f32", "f32", "float"]);
    const halves = dtypeLayout("bfloat16", full);
    assert.deepEqual(Array.from(halves.encode(Float32Array.from([1.5, -2, 3.140625, -0, Infinity, NaN]))), [0x3fc0, 0xc000, 0x4049, 0x8000, 0x7f80, 0x7fc0]);
    // Rounded to the nearest, ties to even: 1 + 2^-8 is halfway between 1 and 1 + 2^-7.
    assert.deepEqual(Array.from(halves.encode([1 + 2 ** -8, 1 + 3 * 2 ** -8, 1 + 2 ** -9])), [0x3f80, 0x3f82, 0x3f80]);
    assert.deepEqual(Array.from(halves.decode(Uint16Array.from([0x3fc0, 0xc000, 0x8000, 0x7f80]))), [1.5, -2, -0, Infinity]);
    assert.ok(Number.isNaN(halves.decode(Uint16Array.from([0x7fc0]))[0]));
    assert.deepEqual(calculated("float64", full), ["f64", "f64", null]);
    assert.deepEqual(calculated("bool", full), ["u8", "u32", null]);
    assert.deepEqual(calculated("float24_e8m15", full), ["f64", "f64", "float"]);
    assert.deepEqual(nativeDTypes(full), ["float32", "int32", "uint32", "bool", "float64"]);
    assert.deepEqual(nativeDTypes(none), ["float32", "int32", "uint32", "bool"]);
});

test("\"auto\" takes the backend where the GPU it opens, the first listed, is NVIDIA's, and never on a CPU", () => {
    const gpu = (vendor, type = 2) => ({ vendor, type });
    assert.equal(takenByAuto([gpu("nvidia")]), true);
    assert.equal(takenByAuto([gpu("nvidia", 1), gpu("intel", 1)]), true);
    assert.equal(takenByAuto([gpu("amd"), gpu("nvidia")]), false);
    assert.equal(takenByAuto([gpu("intel", 1)]), false);
    assert.equal(takenByAuto([gpu("mesa", 4)]), false);
    assert.equal(takenByAuto([gpu("nvidia", 4)]), false);
    assert.equal(takenByAuto([]), false);
});

test("where Vulkan finds no GPU, it says what the system needs: on Linux the package of Mesa's drivers and the group of the GPU's device", () => {
    assert.match(driverHint("linux"), /mesa-vulkan-drivers/);
    assert.match(driverHint("linux"), /\/dev\/dri\/renderD\*: the group "render"/);
    assert.equal(driverHint("win32"), "a GPU driver that has Vulkan (the GPU maker's)");
});

test("the SPIR-V builder declares each type and constant once, and writes the sections in the specification's order", () => {
    assert.deepEqual(stringWords("main"), [0x6e69616d, 0], "a string with its NUL, padded to a word");
    assert.deepEqual(stringWords("abc"), [0x00636261]);
    const m = new SpirvModule();
    const uint = m.intType(32, false);
    assert.equal(m.intType(32, false), uint, "a type is declared once");
    assert.notEqual(m.intType(32, true), uint);
    assert.equal(m.constant(uint, 7), m.constant(uint, 7), "a constant is declared once");
    const words = (type, value) => {
        const module = new SpirvModule();
        const id = module.constant(module[type[0]](...type.slice(1)), value);
        const all = module.words();
        const at = all.findIndex((word, index) => index >= 5 && (word & 0xffff) === Op.Constant && all[index + 2] === id);
        return Array.from(all.subarray(at + 3, at + (all[at] >>> 16)));
    };
    assert.deepEqual(words(["floatType", 32], 1), [0x3f800000]);
    assert.deepEqual(words(["floatType", 64], -2), [0, 0xc0000000], "64 bits, the low word first");
    assert.deepEqual(words(["floatType", 16], 1), [0x3c00], "16 bits in the low half");
    assert.deepEqual(words(["intType", 16, true], -1), [0xffffffff], "a signed 16-bit integer, sign-extended");
    assert.deepEqual(words(["intType", 64, false], 2n ** 40n + 3n), [3, 256]);
    const shader = probeShader(true);
    assert.equal(shader[0], MAGIC);
    assert.equal(shader[1], VERSION_1_6);
    // The opcodes in order: capabilities, the memory model, the entry point, its modes, then the rest.
    const opcodes = [];
    for (let at = 5; at < shader.length; at += shader[at] >>> 16) {
        opcodes.push(shader[at] & 0xffff);
    }
    const first = (opcode) => opcodes.indexOf(opcode);
    assert.ok(first(Op.Capability) === 0 && first(Op.MemoryModel) > opcodes.lastIndexOf(Op.Capability));
    assert.ok(first(Op.EntryPoint) > first(Op.MemoryModel) && first(Op.ExecutionMode) > first(Op.EntryPoint));
    assert.ok(first(Op.Decorate) > first(Op.ExecutionMode) && first(Op.TypeVoid) > opcodes.lastIndexOf(Op.MemberDecorate));
    assert.ok(first(Op.Function) > opcodes.lastIndexOf(Op.Constant) && opcodes.at(-1) === Op.FunctionEnd);
    assert.ok(opcodes.includes(Op.Capability) && shader.includes(Capability.SignedZeroInfNanPreserve));
    assert.ok(!probeShader(false).includes(Capability.SignedZeroInfNanPreserve), "NaN kept only where asked");
});

test("spirv-val finds the probe's shader valid for Vulkan 1.3", { "skip": spirvValSkip }, () => {
    assert.deepEqual(invalidModules({ "preserving": probeShader(true), "plain": probeShader(false) }), []);
});
