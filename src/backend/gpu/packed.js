// Packed variables of the GPU backends that have memory of their own ("webgpu", "vulkan", "cuda";
// step 10 of the distribution plan, and of the hardening plan for the native ones): an int8 or
// uint8 variable that is not trained takes 8 bits on the GPU, an int4 or uint4 one 4, four or eight
// values to a 32-bit word, where the device holds the dtype wider (every value of these dtypes takes
// 32 bits on "webgpu"; on "vulkan" and "cuda" int8 has 8 bits of its own, int4 32). Kernels read
// values as the device holds them, so a step that reads such a variable is given a buffer of them
// that an unpack kernel fills from the words, and that lives as long as the step
// (variables/device-store.js), unless every reader unpacks it as it loads it
// (executable/packed-reads.js); what stays on the GPU is the size the weights take in a file.
// Packing and unpacking are exact. How a backend makes and runs the unpack kernel is its own
// (`kernels`: webgpu/device/packed.js, vulkan/device/packed.js).

import { getDType } from "../../core/dtype/index.js";

const BITS = { "int8": 8, "uint8": 8, "int4": 4, "uint4": 4 };
const WORKGROUP = 256;
// Values whose bytes on the device tell the bits it holds a dtype in.
const SAMPLE = 1024;

export class PackedVariables {
    #device;
    #kernels;
    // Source -> handle of the unpack kernels made.
    #made = new Map();

    /**
     * `kernels`: { make(source) -> a pipeline's handle of WGSL `source`, run(handle, [source,
     * target], grid) -> queues it on two buffers, storage(dtype) -> the WGSL type the device holds
     * the dtype in, compiled() (optional) -> resolves once the pipelines made so far compiled }.
     */
    constructor(device, kernels) {
        this.#device = device;
        this.#kernels = kernels;
    }

    /**
     * The bits a variable takes packed, or null where it is not packed: one that is trained, or of
     * a dtype the device holds in no more bits (int8 on "vulkan" and "cuda").
     */
    bitsOf(variable) {
        const bits = BITS[variable.dtype];
        if (bits === undefined || variable.trainable || variable.masterDType !== variable.dtype) {
            return null;
        }
        return (8 * this.#device.byteLength(variable.dtype, SAMPLE)) / SAMPLE > bits ? bits : null;
    }

    // The 32-bit words of `count` values of `bits`.
    #words(count, bits) {
        return Math.ceil(count * bits / 32);
    }

    /** The bytes of a buffer for `count` values packed to `bits`. */
    byteLength(count, bits) {
        return this.#device.byteLength("uint32", this.#words(count, bits));
    }

    /** Writes host values of a variable's dtype into a packed buffer. */
    write(buffer, values, bits) {
        const words = new Uint32Array(this.#words(values.length, bits));
        const per = 32 / bits;
        const mask = 2 ** bits - 1;
        values.forEach((value, index) => {
            words[Math.floor(index / per)] |= (value & mask) << (bits * (index % per));
        });
        this.#device.write(buffer, words, "uint32");
    }

    /** Reads a packed buffer back: resolves, after the next submit, to its values in the dtype's host array. */
    async read(buffer, dtype, count, bits) {
        const words = await this.#device.read(buffer, "uint32", this.#words(count, bits));
        const per = 32 / bits;
        const { signed, array: Array } = getDType(dtype);
        return Array.from({ "length": count }, (_, index) => {
            const raw = (words[Math.floor(index / per)] >>> (bits * (index % per))) & (2 ** bits - 1);
            return signed && raw >= 2 ** (bits - 1) ? raw - 2 ** bits : raw;
        });
    }

    // The unpack kernel of `count` values of a dtype packed to `bits`: { handle, grid }.
    #kernel(dtype, count, bits) {
        const storage = this.#kernels.storage(dtype);
        const { signed } = getDType(dtype);
        const groups = Math.ceil(count / WORKGROUP);
        const width = Math.min(groups, this.#device.target.maxWorkgroups);
        const value = signed ? `bitcast<i32>(raw << ${32 - bits}u) >> ${32 - bits}u` : (storage === "i32" ? "i32(raw)" : "raw");
        const source = [
            "@group(0) @binding(0) var<storage, read> words: array<u32>;",
            `@group(0) @binding(1) var<storage, read_write> output0: array<${storage}>;`,
            `@compute @workgroup_size(${WORKGROUP})`,
            "fn main(@builtin(global_invocation_id) id: vec3<u32>) {",
            `    let i = id.x + id.y * ${width * WORKGROUP}u;`,
            `    if (i >= ${count}u) {`,
            "        return;",
            "    }",
            `    let raw = (words[i / ${32 / bits}u] >> ((i % ${32 / bits}u) * ${bits}u)) & ${2 ** bits - 1}u;`,
            `    output0[i] = ${value};`,
            "}"
        ].join("\n");
        if (!this.#made.has(source)) {
            this.#made.set(source, this.#kernels.make(source));
        }
        return { "handle": this.#made.get(source), "grid": [width, Math.ceil(groups / width), 1] };
    }

    /** Resolves once the unpack kernels of these ([{ dtype, count, bits }]) have compiled. */
    async prepare(variables) {
        variables.filter(({ count }) => count > 0).forEach(({ dtype, count, bits }) => this.#kernel(dtype, count, bits));
        await this.#kernels.compiled?.();
    }

    /**
     * Queues the unpacking of `count` values of a dtype from a packed buffer into `target`, which
     * holds them as the device does; its kernel prepared (prepare()).
     */
    unpack(source, target, dtype, count, bits) {
        if (count === 0) {
            return;
        }
        const { handle, grid } = this.#kernel(dtype, count, bits);
        this.#kernels.run(handle, [source, target], grid);
    }
}
