// The checks that load what this tool may not: whether Playwright's browsers start, whether the
// webgpu package (Dawn) finds an adapter that the library's "webgpu" backend accepts, and whether
// the library's "vulkan" backend opens a device (through node:ffi, which prints a warning as it
// loads). Each runs in a Node process of its own, from the source text below, so that this tool
// imports nothing from node_modules/ and runs before `npm install`. "There" means what it means to
// the tests: a browser starts as tests/browser/browser-pages.js starts it (Chromium: Playwright's,
// or else Microsoft Edge), and a GPU opens a device as the GPU cases open one.

import { spawnSync } from "node:child_process";
import { ROOT } from "./facts.js";

// Prints { playwright, engines: { chromium, firefox, webkit } }, each engine { there, version,
// channel, downloaded (whether Playwright's browser is on disk), error }.
const BROWSERS = `
import { existsSync, readFileSync } from "node:fs";
const playwright = await import("playwright");
const engines = {};
for (const engine of ["chromium", "firefox", "webkit"]) {
    const downloaded = existsSync(playwright[engine].executablePath());
    const failures = [];
    for (const channel of engine === "chromium" ? ["chromium", "msedge"] : [undefined]) {
        try {
            const browser = await playwright[engine].launch({ "headless": true, channel, "timeout": 60000 });
            engines[engine] = { "there": true, "version": browser.version(), "channel": channel ?? engine, downloaded, "error": null };
            await browser.close();
            break;
        } catch (error) {
            failures.push((channel && channel !== "chromium" ? channel + ": " : "") + error.message.split("\\n")[0]);
        }
    }
    engines[engine] ??= { "there": false, "version": null, "channel": null, downloaded, "error": failures.join("; ") };
}
const { version } = JSON.parse(readFileSync("node_modules/playwright/package.json", "utf8"));
console.log(JSON.stringify({ "playwright": version, engines }));
process.exit(0);
`;

// Prints { adapter, description, software, device, refused, error }: the adapter Dawn gives for
// high performance, whether it runs on the CPU, and whether the library's backend opens a device
// on it (its probe may refuse one: DeviceRefusedError).
const WEBGPU = `
const result = { "adapter": null, "description": null, "software": false, "device": null, "refused": null, "error": null };
try {
    const { create } = await import("webgpu");
    const adapter = await create([]).requestAdapter({ "powerPreference": "high-performance" });
    if (adapter) {
        const { info } = adapter;
        result.adapter = info.device || info.description || info.vendor || "an adapter";
        result.description = info.description || null;
        const text = [info.device, info.description, info.architecture].join(" ");
        result.software = Boolean(info.isFallbackAdapter || adapter.isFallbackAdapter) || /llvmpipe|lavapipe|swiftshader|warp|basic render|software/i.test(text);
        const { "default": webgpu } = await import("./src/backend/webgpu/index.js");
        try {
            const device = await webgpu.createDevice({ "resource": "dependency-check" });
            result.device = device.name ?? result.adapter;
            device.destroy();
        } catch (error) {
            result[error.name === "DeviceRefusedError" ? "refused" : "error"] = error.message.split("\\n")[0];
        }
    }
} catch (error) {
    result.error = error.message.split("\\n")[0];
}
console.log(JSON.stringify(result));
process.exit(0);
`;

// Prints { missing, device, software, refused, error }: why Vulkan cannot be reached from this Node
// (no node:ffi, no loader, no GPU of Vulkan 1.3), or the device the "vulkan" backend opens on its
// first GPU, and whether that runs on the CPU (VK_PHYSICAL_DEVICE_TYPE_CPU: lavapipe).
const VULKAN = `
const result = { "missing": null, "device": null, "software": false, "refused": null, "error": null };
try {
    const { openInstance } = await import("./src/backend/vulkan/device/instance.js");
    const vulkan = await openInstance();
    if (vulkan.missing || vulkan.devices.length === 0) {
        result.missing = vulkan.missing ?? "Vulkan finds no GPU of Vulkan 1.3";
    } else {
        result.software = vulkan.devices[0].type === 4;
        const { "default": backend } = await import("./src/backend/vulkan/index.js");
        try {
            const device = await backend.createDevice({ "resource": "dependency-check" });
            result.device = device.name;
            device.destroy();
        } catch (error) {
            result[error.name === "DeviceRefusedError" ? "refused" : "error"] = error.message.split("\\n")[0];
        }
    }
} catch (error) {
    result.error = error.message.split("\\n")[0];
}
console.log(JSON.stringify(result));
process.exit(0);
`;

// Prints { missing, device, refused, error }: why NVIDIA's driver cannot be reached from this Node
// (no node:ffi, no driver, one of CUDA 12 or older, no GPU), or the device the "cuda" backend
// opens on its first GPU.
const CUDA = `
const result = { "missing": null, "device": null, "refused": null, "error": null };
try {
    const { listGpus } = await import("./src/backend/cuda/device/instance.js");
    const gpus = await listGpus();
    if (!Array.isArray(gpus) || gpus.length === 0) {
        result.missing = gpus.missing ?? "NVIDIA's driver finds no CUDA GPU here";
    } else {
        const { "default": backend } = await import("./src/backend/cuda/index.js");
        try {
            const device = await backend.createDevice({ "resource": "dependency-check" });
            result.device = device.name;
            device.destroy();
        } catch (error) {
            result[error.name === "DeviceRefusedError" ? "refused" : "error"] = error.message.split("\\n")[0];
        }
    }
} catch (error) {
    result.error = error.message.split("\\n")[0];
}
console.log(JSON.stringify(result));
process.exit(0);
`;

// Runs a probe's source in a Node process of its own, in the repository: its result, or { error }.
function runProbe(source, timeout) {
    const result = spawnSync(process.execPath, ["--input-type=module", "--eval", source], { "cwd": ROOT, "encoding": "utf8", timeout, "windowsHide": true });
    const line = (result.stdout ?? "").trim().split(/\r?\n/).reverse().find((text) => text.startsWith("{"));
    if (line) {
        return JSON.parse(line);
    }
    const why = result.error?.code === "ETIMEDOUT" ? `no answer in ${timeout / 1000} s` : ((result.stderr ?? "").trim().split(/\r?\n/).find((text) => /Error/.test(text)) ?? `exit code ${result.status}`);
    return { "error": why };
}

/** Whether Playwright's browsers start (see BROWSERS), or { error }. */
export const probeBrowsers = () => runProbe(BROWSERS, 240000);

/** Whether WebGPU in Node finds an adapter the library opens (see WEBGPU). */
export const probeWebGpu = () => runProbe(WEBGPU, 120000);

/** Whether the "vulkan" backend opens a device here (see VULKAN). */
export const probeVulkan = () => runProbe(VULKAN, 120000);

/** Whether the "cuda" backend opens a device here (see CUDA). */
export const probeCuda = () => runProbe(CUDA, 120000);
