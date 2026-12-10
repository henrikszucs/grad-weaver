// Finding WebGPU: browsers and Deno have it built in (navigator.gpu); Node uses the "webgpu"
// package (Dawn) if it is installed, loaded in a way that bundlers leave alone. Also the GPUs it
// offers (listAdapters()), and an adapter for a resource's `device` option (adapterFor()), or one
// through OpenGL (openGlAdapter()).

import { chooseDevice, noDeviceNamed } from "../devices.js";

// Dawn's options (as "adapter=<name>") -> the WebGPU entry point of this runtime with them, or
// null. Looked up once each.
const pending = new Map();

const inNode = () => typeof process === "object" && typeof process.versions?.node === "string";

/**
 * The WebGPU entry point of this runtime, or null. `dawn` are options of Node's Dawn ("adapter=
 * <name>"); elsewhere there is only the one entry point, and options give null.
 */
export function findGPU(dawn = []) {
    const key = dawn.join("\n");
    if (!pending.has(key)) {
        pending.set(key, (async () => {
            if (globalThis.navigator?.gpu) {
                return dawn.length === 0 ? globalThis.navigator.gpu : null;
            }
            if (inNode()) {
                try {
                    // The name is put together when this runs, so that neither the minifier nor a
                    // bundler sees a fixed module name: a browser bundle must not try to include
                    // the package, and browsers never get here.
                    const name = ["web", "gpu"].join("");
                    const { create } = await import(/* webpackIgnore: true */ /* @vite-ignore */ name);
                    return create(dawn);
                } catch {
                    return null;
                }
            }
            return null;
        })());
    }
    return pending.get(key);
}

// The name of an adapter: its `device` (Dawn's: "nvidia-geforce-gtx-1660-ti"), or what else its
// info says, where the runtime gives no `device` (browsers). Also a GPUDevice's, by its adapterInfo.
export function nameOf({ vendor, architecture, device, description }) {
    return device || [description, vendor, architecture].filter(Boolean).join(" ") || "GPU";
}

/**
 * The GPUs WebGPU offers here, as gw.backend.listDevices() gives them: an adapter of each power
 * preference, high-performance first, the distinct ones; { index, name, vendor, powerPreference }.
 */
export async function listAdapters() {
    const gpu = await findGPU();
    const found = [];
    for (const powerPreference of ["high-performance", "low-power"]) {
        const adapter = await gpu?.requestAdapter({ powerPreference }).catch(() => null);
        if (!adapter) {
            continue;
        }
        const { info } = adapter;
        const key = [info.vendor, info.architecture, info.device, info.description].join("\n");
        if (!found.some((each) => each.key === key)) {
            found.push({ key, "name": nameOf(info), "vendor": info.vendor || "", powerPreference });
        }
    }
    return found.map(({ name, vendor, powerPreference }, index) => ({ index, name, vendor, powerPreference }));
}

/**
 * The adapter of a resource on Dawn's OpenGL backend (option `api` "opengl", in Node), by its name or
 * the default one: { adapter, name }. OpenGL has only WebGPU's compatibility mode. It reaches a GPU
 * without a Vulkan driver, as an NVIDIA card in WSL, where Mesa's d3d12 driver runs OpenGL on it.
 */
export async function openGlAdapter(device) {
    if (device !== undefined && typeof device !== "string") {
        throw new TypeError("With the \"api\" \"opengl\", \"device\" is the name of a GPU.");
    }
    // Asked for by its options, the entry point stays in `pending`: Dawn ends the process once it
    // is collected while a device of its is in use.
    const gpu = inNode() ? await findGPU(["backend=opengl", ...(device === undefined ? [] : [`adapter=${device}`])]) : null;
    const adapter = await gpu?.requestAdapter({ "featureLevel": "compatibility" }).catch(() => null);
    if (!adapter) {
        throw new Error("WebGPU finds no GPU through OpenGL here. It needs Node with the \"webgpu\" package, and a libEGL.so that can be loaded (on Debian and Ubuntu: libegl-dev). In WSL, set the environment variable GALLIUM_DRIVER=d3d12 for the GPU of Windows.");
    }
    return { adapter, "name": nameOf(adapter.info) };
}

/**
 * The adapter of a resource: the default GPU (high-performance) without `device`; else the GPU it
 * chooses (see backend/devices.js), and in Node, for a name no listed GPU has, the GPU Dawn finds
 * by that name. Resolves to { adapter, name }, or rejects where WebGPU has no such GPU.
 */
export async function adapterFor(device) {
    let gpu = await findGPU();
    let powerPreference = "high-performance";
    if (device !== undefined) {
        const listed = await listAdapters();
        const chosen = chooseDevice(listed, device, "webgpu");
        if (chosen) {
            ({ powerPreference } = chosen);
        } else {
            gpu = inNode() ? await findGPU([`adapter=${device}`]) : null;
            const found = await gpu?.requestAdapter({ powerPreference }).catch((error) => error);
            if (!found || found instanceof Error) {
                throw noDeviceNamed(listed, device, "webgpu", found instanceof Error ? ` Dawn: ${found.message.split("\n")[0]}` : "");
            }
            return { "adapter": found, "name": nameOf(found.info) };
        }
    }
    const adapter = await gpu?.requestAdapter({ powerPreference });
    if (!adapter) {
        throw new Error("WebGPU has no GPU to offer in this runtime.");
    }
    return { adapter, "name": nameOf(adapter.info) };
}
