// A stand-in of NVIDIA's driver library, for what of the "cuda" backend's refusals needs no GPU
// (cuda-versions.test.js): an FFI, as src/backend/gpu/ffi.js gives one, whose open() gives
// functions of JavaScript that answer as a driver of a given version with given GPUs would. A
// library it does not have, and symbols it lacks, throw as the runtimes' FFIs do; `opened`
// records what was asked of it.

// The GPUs a stand-in may have: { name, capability, memory, multiprocessors }.
export const RTX_3090 = { "name": "NVIDIA GeForce RTX 3090", "capability": [8, 6], "memory": 24 * 2 ** 30, "multiprocessors": 82 };
export const GTX_980 = { "name": "NVIDIA GeForce GTX 980", "capability": [5, 2], "memory": 4 * 2 ** 30, "multiprocessors": 16 };
export const GTX_780 = { "name": "NVIDIA GeForce GTX 780", "capability": [3, 5], "memory": 3 * 2 ** 30, "multiprocessors": 12 };

// CUdevice_attribute values (cuda.h), as a GPU answers them.
const attributeOf = (gpu, attribute) => ({
    1: 1024, 5: 2 ** 31 - 1, 8: 49152, 10: 32, 16: gpu.multiprocessors, 17: 1, 75: gpu.capability[0], 76: gpu.capability[1], 97: 101376
})[attribute] ?? 0;

/**
 * A stand-in FFI: a driver of CUDA `version` (13050 is 13.5) whose cuInit returns `init`, with
 * `gpus`; `library: false` where there is no driver, `lacking` the symbols it does not have.
 */
export function standInFfi({ version = 13050, init = 0, gpus = [RTX_3090], lacking = [], library = true } = {}) {
    const answers = {
        "cuInit": () => init,
        "cuDriverGetVersion": (out) => {
            out[0] = version;
            return 0;
        },
        "cuDeviceGetCount": (out) => {
            out[0] = gpus.length;
            return 0;
        },
        "cuDeviceGet": (out, index) => {
            out[0] = index;
            return 0;
        },
        "cuDeviceGetName": (out, length, device) => {
            out.set(new TextEncoder().encode(`${gpus[device].name}\0`).subarray(0, length));
            return 0;
        },
        "cuDeviceTotalMem_v2": (out, device) => {
            out[0] = BigInt(gpus[device].memory);
            return 0;
        },
        "cuDeviceGetUuid_v2": (out, device) => {
            out.fill(device + 1);
            return 0;
        },
        "cuDeviceGetAttribute": (out, attribute, device) => {
            out[0] = attributeOf(gpus[device], attribute);
            return 0;
        }
    };
    const opened = [];
    return {
        "name": "stand-in",
        opened,
        open(name, signatures) {
            const symbols = Object.keys(signatures);
            opened.push({ name, symbols });
            if (!library) {
                throw new Error(`${name}: no such library`);
            }
            const absent = symbols.find((symbol) => lacking.includes(symbol));
            if (absent !== undefined) {
                throw new Error(`${name} has no symbol ${absent}`);
            }
            return {
                "functions": Object.fromEntries(symbols.map((symbol) => [symbol, answers[symbol] ?? (() => 0)])),
                "pointerOf": () => 0n,
                "memoryAt": (address, byteLength) => new ArrayBuffer(byteLength)
            };
        }
    };
}
