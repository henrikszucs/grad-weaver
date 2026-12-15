// The Vulkan instance, made once a process, and the GPUs it finds: each physical device with
// what the backend needs to know of it (properties.js), in the order listDevices() gives them:
// discrete GPUs first, software ones (lavapipe) last. Also the choice of one by a resource's
// `device` option (backend/devices.js), and where "auto" takes the backend.

import { chooseDevice, noDeviceNamed } from "../../devices.js";
import { openDriver } from "../driver/index.js";
import { cString } from "../driver/layouts.js";
import { check, resultName } from "../driver/results.js";
import { describe } from "./properties.js";

// The Vulkan version the backend asks for, and needs of a GPU: 1.3.
export const API_VERSION = (1 << 22) | (3 << 12);
const versionOf = (packed) => `${packed >>> 22}.${(packed >>> 12) & 0x3ff}`;

// Devices of each VkPhysicalDeviceType, in the order they are listed: discrete, integrated,
// virtual, other, CPU.
const TYPE_ORDER = [2, 1, 3, 0, 4];
const CPU_TYPE = 4;

// The vendors on whose GPUs "auto" takes the backend, before "webgpu": those it was measured
// faster on (step 4 of docs/plans/2026-12-15-vulkan-backend.md: NVIDIA's RTX 3090). On the
// others' it passes over it until it is measured there (step 7).
const FASTER_ON = new Set(["nvidia"]);

let opening = null;

/** What a system needs for Vulkan to find a GPU, said where it finds none (`platform`: Node's). */
export function driverHint(platform = globalThis.process?.platform) {
    return platform === "linux"
        ? "a GPU driver with Vulkan (Mesa's, the package mesa-vulkan-drivers, has one for AMD, Intel and NVIDIA GPUs and one in software, lavapipe; or NVIDIA's), and a user who may open the GPU (/dev/dri/renderD*: the group \"render\")"
        : "a GPU driver that has Vulkan (the GPU maker's)";
}

/**
 * Resolves to Vulkan here, made once: { driver, instance, devices }, devices those of the GPUs it
 * finds that the backend can use (properties.js describe()), in their order; or { missing }, why
 * there is none.
 */
export function openInstance() {
    opening ??= create();
    return opening;
}

async function create() {
    const driver = await openDriver();
    if (driver.missing) {
        return driver;
    }
    const { vk, structure } = driver;
    const version = new Uint32Array(new ArrayBuffer(4));
    if (vk.vkEnumerateInstanceVersion(version) < 0 || version[0] < API_VERSION) {
        return { "missing": `its Vulkan loader (${driver.library}) has Vulkan ${versionOf(version[0])}, and the backend needs 1.3` };
    }
    const application = structure("VkApplicationInfo", { "pApplicationName": cString("GradWeaver"), "pEngineName": cString("GradWeaver"), "apiVersion": API_VERSION });
    const handle = new BigUint64Array(1);
    const result = vk.vkCreateInstance(structure("VkInstanceCreateInfo", { "pApplicationInfo": application }).bytes, null, handle);
    if (result < 0) {
        return { "missing": `Vulkan could not be started (${resultName(result)}): it needs ${driverHint()}` };
    }
    const [instance] = handle;
    const physical = handlesOf(driver, instance);
    const devices = physical.map((each) => describe(driver, each)).filter((device) => device.apiVersion >= API_VERSION);
    devices.sort((a, b) => TYPE_ORDER.indexOf(a.type) - TYPE_ORDER.indexOf(b.type));
    devices.forEach((device, index) => {
        device.index = index;
    });
    return { driver, instance, devices };
}

// The handles of the physical devices of an instance.
function handlesOf({ vk }, instance) {
    const count = new Uint32Array(new ArrayBuffer(4));
    check(vk.vkEnumeratePhysicalDevices(instance, count, null), "vkEnumeratePhysicalDevices");
    const handles = new BigUint64Array(count[0]);
    check(vk.vkEnumeratePhysicalDevices(instance, count, handles), "vkEnumeratePhysicalDevices");
    return Array.from(handles.subarray(0, count[0]));
}

/**
 * True if "auto" takes the backend where Vulkan finds `devices` (openInstance()'s): the first
 * listed, which it opens, is a GPU (not a CPU, as lavapipe is) of a vendor in FASTER_ON.
 */
export function takenByAuto(devices) {
    const [first] = devices;
    return first !== undefined && first.type !== CPU_TYPE && FASTER_ON.has(first.vendor);
}

/** The GPUs Vulkan offers here, as gw.backend.listDevices() gives them. */
export async function listPhysicalDevices() {
    const { devices = [] } = await openInstance();
    return devices.map(({ index, name, vendor, type }) => ({ index, name, vendor, "powerPreference": type === 2 ? "high-performance" : "low-power" }));
}

/**
 * The physical device of a resource (describe()'s), chosen by its `device` option: an index or a
 * name; without one, the first listed. Rejects where Vulkan is missing or has no such GPU.
 */
export async function physicalDeviceFor(device) {
    const vulkan = await openInstance();
    if (vulkan.missing) {
        throw new Error(`The "vulkan" backend cannot run here: ${vulkan.missing}.`);
    }
    if (device === undefined) {
        if (vulkan.devices.length === 0) {
            throw new Error(`Vulkan finds no GPU here that has Vulkan 1.3: it needs ${driverHint()}.`);
        }
        return { vulkan, "physical": vulkan.devices[0] };
    }
    const listed = await listPhysicalDevices();
    const chosen = chooseDevice(listed, device, "vulkan");
    if (chosen === null) {
        throw noDeviceNamed(listed, device, "vulkan");
    }
    return { vulkan, "physical": vulkan.devices[chosen.index] };
}
