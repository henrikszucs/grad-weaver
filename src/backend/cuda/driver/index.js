// The "cuda" backend's way to NVIDIA's driver, with no addon: the runtime's FFI (../../gpu/ffi.js)
// opens the driver's library (nvcuda.dll, libcuda.so.1) and calls its functions by the profile
// of the driver's major version (functions.js, versions.js). Nothing of the CUDA toolkit is
// needed: the driver compiles the backend's PTX itself. The driver is opened, initialized and
// asked its version once a process.

import { runtimeFfi } from "../../gpu/ffi.js";
import { signaturesOf } from "./functions.js";
import { CUDA_ERROR_NO_DEVICE, resultName } from "./results.js";
import { isaOf, profileFor, versionText } from "./versions.js";

// NVIDIA's driver library of each system; in WSL, Windows' driver puts it on the library path.
const LIBRARIES = { "win32": "nvcuda.dll", "linux": "libcuda.so.1" };

// What a system needs where the driver is missing: on Linux NVIDIA's own driver (not Mesa's
// nouveau or NVK), which in WSL is Windows' (/usr/lib/wsl/lib holds its libcuda.so.1).
const DRIVER_NEEDED = {
    "win32": "NVIDIA's driver of CUDA 13 (R580 or later)",
    "linux": "NVIDIA's driver of CUDA 13 (R580 or later: NVIDIA's own, the distribution's package nvidia-driver-580 or later, not Mesa's nouveau or NVK; in WSL, the Windows driver's, which /usr/lib/wsl/lib holds)"
};

// What is asked of every driver before its version is known.
const FIRST = { "cuInit": { "arguments": ["uint32"], "return": "int32" }, "cuDriverGetVersion": { "arguments": ["pointer"], "return": "int32" } };

/** A typed array in memory of its own, which the garbage collector does not move: an out-parameter. */
export const cell = (Type, length = 1) => new Type(new ArrayBuffer(length * Type.BYTES_PER_ELEMENT));

let opening = null;

/**
 * Resolves to the driver, opened once: { cu, version, isa, library, pointerOf, memoryAt }, or
 * { missing } (why there is none) where this runtime cannot reach it.
 * - cu:      the profile's functions, by the names functions.js gives them
 * - version: the driver's CUDA version (13050 is 13.5); isa: the newest PTX ISA it compiles
 * - pointerOf(view), memoryAt(address, byteLength): as ../../gpu/ffi.js gives them
 */
export function openDriver() {
    opening ??= Promise.resolve().then(() => openDriverWith(runtimeFfi(), globalThis.process?.platform ?? globalThis.Deno?.build.os));
    return opening;
}

/**
 * The driver as openDriver() gives it, reached through `ffi` (runtimeFfi() of ../../gpu/ffi.js,
 * or null where the runtime has none) on `platform` ("win32", "linux"): so that the tests reach a
 * stand-in of the driver's library, of any version (tests/unit/backends/cuda-stand-in.js).
 */
export function openDriverWith(ffi, platform) {
    if (ffi === null) {
        const node = globalThis.process?.versions?.node;
        return { "missing": node ? `it needs node:ffi, which Node.js has from 26.9 on (this is ${node})` : "it needs Node.js 26.9 or later (node:ffi), Deno or Bun, whose FFI reaches NVIDIA's driver" };
    }
    if (ffi.missing !== undefined) {
        return { "missing": ffi.missing };
    }
    const library = LIBRARIES[platform];
    if (library === undefined) {
        return { "missing": `NVIDIA's driver has no library the backend knows on ${platform}` };
    }
    let first;
    try {
        first = ffi.open(library, FIRST);
    } catch {
        return { "missing": `there is no NVIDIA driver here (${library}): the backend needs ${DRIVER_NEEDED[platform]}` };
    }
    const initialized = first.functions.cuInit(0);
    if (initialized === CUDA_ERROR_NO_DEVICE) {
        return { "missing": platform === "linux" ? "NVIDIA's driver finds no CUDA GPU here (on Linux, its device files /dev/nvidia* must be open to the user)" : "NVIDIA's driver finds no CUDA GPU here" };
    }
    if (initialized !== 0) {
        return { "missing": `NVIDIA's driver could not start (${resultName(initialized)})` };
    }
    const number = cell(Int32Array);
    first.functions.cuDriverGetVersion(number);
    const version = number[0];
    const { profile, missing } = profileFor(version);
    if (missing !== undefined) {
        return { missing };
    }
    let opened;
    try {
        opened = ffi.open(library, signaturesOf(profile));
    } catch (error) {
        return { "missing": `NVIDIA's driver of CUDA ${versionText(version)} lacks a function the backend calls (${error.message})` };
    }
    const cu = Object.fromEntries(Object.entries(profile).map(([name, { symbol }]) => [name, opened.functions[symbol]]));
    return { cu, version, "isa": isaOf(version), library, "pointerOf": opened.pointerOf, "memoryAt": opened.memoryAt };
}
