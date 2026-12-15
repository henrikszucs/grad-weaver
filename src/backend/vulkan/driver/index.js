// The "vulkan" backend's way to Vulkan, with no addon: the runtime's FFI opens the Vulkan loader
// (the library LIBRARIES names for this system) and calls its functions (functions.js) with
// structures written into memory of their own (layouts.js). The FFI is Node's node:ffi (Node 26.9
// and later, where it needs no flag); Deno's and Bun's come later (docs/plans/
// 2026-12-15-vulkan-backend.md). It is reached through process.getBuiltinModule(), which neither
// a bundler nor a browser sees, so that the library loads where there is none.

import { FUNCTIONS } from "./functions.js";
import { Structure } from "./layouts.js";

// The Vulkan loader of each system: Windows' comes with the GPU's driver; on Linux it is the
// distribution's (libvulkan1), the name without ".1" only in its development package.
const LIBRARIES = { "win32": "vulkan-1.dll", "linux": "libvulkan.so.1", "darwin": "libvulkan.1.dylib" };

let opening = null;

/**
 * Resolves to the driver, opened once: { vk, library, pointerOf, memoryAt, structure }, or
 * { missing } (why there is none) where this runtime cannot reach Vulkan.
 * - vk:              the functions of functions.js, by name
 * - pointerOf(view): the address of a typed array's memory, a bigint
 * - memoryAt(address, byteLength): an ArrayBuffer over memory that Vulkan mapped
 * - structure(name, values, count): a new Structure (layouts.js)
 */
export function openDriver() {
    opening ??= Promise.resolve().then(open);
    return opening;
}

/** True where this runtime has the FFI the backend reaches Vulkan with (node:ffi). */
export function hasFfi() {
    return typeof nodeFfi()?.dlopen === "function";
}

function nodeFfi() {
    try {
        return globalThis.process?.getBuiltinModule?.("node:ffi") ?? null;
    } catch {
        return null;
    }
}

function open() {
    const ffi = nodeFfi();
    if (typeof ffi?.dlopen !== "function") {
        const node = globalThis.process?.versions?.node;
        return { "missing": node ? `it needs node:ffi, which Node.js has from 26.9 on (this is ${node})` : "it needs Node.js 26.9 or later, whose node:ffi reaches Vulkan" };
    }
    const library = LIBRARIES[globalThis.process.platform];
    if (library === undefined) {
        return { "missing": `it knows no Vulkan loader on ${globalThis.process.platform}` };
    }
    let vk;
    try {
        ({ "functions": vk } = ffi.dlopen(library, FUNCTIONS));
    } catch (error) {
        const loader = /dlsym/.test(error.message) ? `its Vulkan loader (${library}) is older than Vulkan 1.3` : `there is no Vulkan loader (${library}): a GPU driver installs it${library.endsWith(".so.1") ? ", or the package libvulkan1" : ""}`;
        return { "missing": loader };
    }
    const pointerOf = (view) => ffi.getRawPointer(view);
    return {
        vk,
        library,
        pointerOf,
        "memoryAt": (address, byteLength) => ffi.toArrayBuffer(address, byteLength, false),
        "structure": (name, values, count) => new Structure(name, pointerOf, values, count)
    };
}
