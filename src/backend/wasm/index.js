// The "wasm" backend: the CPU, with kernels in WebAssembly SIMD for the heaviest ops (see
// docs/plans/done/2026-11-30-webassembly-backend.md). This module is the backend (see "Backend
// interface" in docs/plans/2026-11-27-core-architecture.md): its device (device.js) is a
// WebAssembly memory, on which every "js" kernel and the "js" kernel generator run as they are, so
// it runs every op and dtype, with the interpreter's results bit for bit. Its own kernels
// (kernels/), written as WebAssembly text and assembled when first used (assembler/), take the
// heaviest ops: the matrix products, the convolutions, attention, normalization and the
// reductions (pooling among them); and its own generator (emit.js) makes fused element-wise
// groups of float32 and bool values WebAssembly too.

import { inheritKernels } from "../kernels.js";
// The "js" kernels and generator, which this backend runs too, register themselves as they load.
import "../js/index.js";
import { poolFromOptions } from "../cpu/threads/options.js";
import { WasmDevice } from "./device.js";
// Its own kernels register themselves as they load, and so does its generator.
import "./kernels/index.js";
import "./emit.js";

// A module whose one function returns a 128-bit SIMD constant: where it compiles, the runtime
// has WebAssembly SIMD, and allows compiling WebAssembly (a Content Security Policy without
// 'wasm-unsafe-eval' does not).
const SIMD_PROBE = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    // Types: () -> v128.
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
    // Functions: one, of type 0.
    0x03, 0x02, 0x01, 0x00,
    // Code: no locals, v128.const of 16 zero bytes, end.
    0x0a, 0x16, 0x01, 0x14, 0x00, 0xfd, 0x0c, ...new Array(16).fill(0), 0x0b
]);

let available = null;

export default {
    "name": "wasm",
    "interfaceVersion": 1,
    async isAvailable() {
        if (available === null) {
            try {
                available = typeof WebAssembly === "object" && WebAssembly.validate(SIMD_PROBE) && new WebAssembly.Module(SIMD_PROBE) instanceof WebAssembly.Module;
            } catch {
                available = false;
            }
        }
        return available;
    },
    /**
     * - options: { threads }: how many threads compute the device's steps (default 1), as on
     *   "js". With more than one, the device's memory is shared memory.
     */
    async createDevice({ resource, options }) {
        const pool = await poolFromOptions(options, "wasm");
        try {
            return new WasmDevice(resource, pool);
        } catch (error) {
            pool?.destroy();
            throw error;
        }
    }
};

// Every op without a kernel of its own runs on the "js" kernels; fused element-wise groups run in
// WebAssembly where its generator (emit.js) takes them, and on the "js" generator's code otherwise.
inheritKernels("wasm", "js");
