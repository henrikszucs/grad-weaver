// The Shader class, which builds the source of one compute shader for a device: buffers in the
// type each dtype is stored in, loads and stores, conversions and rounding between dtypes, and
// the helper functions (rounding.js, functions.js, math.js) that these need.

import { getDType } from "../../../core/dtype/index.js";
import { layoutOf } from "../dtypes.js";
import { MAX_F32, MIN_F32, QUANTIZE_F32, RELU_F32, SIGMOID_F32, TANH_F32, WRAP_TO_U32 } from "./functions.js";
import { MATH } from "./math.js";
import { floatRounding, tableRounding } from "./rounding.js";

// The zero of each type that values are calculated in (f64: of the "vulkan" backend, whose
// Shader the shaders of shaders/ are also built with, through shaderFor()).
export const ZERO = { "f32": "0.0", "i32": "0i", "u32": "0u", "f64": "f64(0.0)" };

// The bytes of a value of each of those types, in a buffer of them (a kernel's scratch memory).
export const BYTES = { "f32": 4, "i32": 4, "u32": 4, "f64": 8 };

// Invocations per workgroup, in every kernel but the tiled matmul.
export const WORKGROUP = 256;

// A call of a subgroup's function (subgroupShuffleXor(...)), which WGSL has only where the source
// enables subgroups.
const SUBGROUP_CALL = /\bsubgroup\w*\(/;

/**
 * The Shader a shader for a device of `target` is built with: the target's own class where it
 * names one (the "vulkan" backend's, kernels/shader.js there, which builds the same shaders for
 * its dtypes), else this one.
 */
export function shaderFor(target) {
    return new (target.Shader ?? Shader)(target);
}

/**
 * Builds one compute shader for a device. It knows how the device holds each dtype (see
 * dtypes.js), declares the buffers, and collects the helper functions that rounding to narrow
 * dtypes needs. `target` is { f16, maxWorkgroups, parallelWorkgroups } of the device.
 */
export class Shader {
    #target;
    #helpers = new Map();
    #usesF16 = false;

    constructor(target) {
        this.#target = target;
    }

    get maxWorkgroups() {
        return this.#target.maxWorkgroups;
    }

    // The workgroups that keep the GPU busy: work is spread over at least this many where it can be.
    get parallelWorkgroups() {
        return this.#target.parallelWorkgroups;
    }

    layout(dtype) {
        const found = layoutOf(dtype, this.#target);
        if (found === null) {
            throw new Error(`The GPU cannot hold dtype ${dtype}.`);
        }
        if (found.storage === "f16") {
            this.#usesF16 = true;
        }
        return found;
    }

    // The WGSL type a dtype is calculated in: f32, i32 or u32.
    computeOf(dtype) {
        return this.layout(dtype).compute;
    }

    // A buffer element of a dtype, as the type it is calculated in.
    load(expression, dtype) {
        return this.layout(dtype).storage === "f16" ? `f32(${expression})` : expression;
    }

    // Element `index` of a packed input (`array`, values of `bits` bits of an integer dtype, packed
    // into 32-bit words, device/packed.js), as the type the dtype is calculated in.
    unpacked(array, index, bits, dtype) {
        const raw = `((${array}[(${index}) / ${32 / bits}u] >> (((${index}) % ${32 / bits}u) * ${bits}u)) & ${2 ** bits - 1}u)`;
        const compute = this.computeOf(dtype);
        if (getDType(dtype).signed) {
            return `(bitcast<i32>(${raw} << ${32 - bits}u) >> ${32 - bits}u)`;
        }
        return compute === "i32" ? `i32(${raw})` : raw;
    }

    // A calculated value of a dtype (already rounded to it), as its buffer holds it.
    store(expression, dtype) {
        return this.layout(dtype).storage === "f16" ? `f16(${expression})` : expression;
    }

    // The bindings of inputs and outputs of these dtypes; an input in `packed` (position -> bits)
    // holds its values packed into 32-bit words (device/packed.js).
    buffers(inputs, outputs, packed = new Map()) {
        const lines = inputs.map((dtype, position) => `@group(0) @binding(${position}) var<storage, read> input${position}: array<${packed.has(position) ? "u32" : this.layout(dtype).storage}>;`);
        outputs.forEach((dtype, position) => lines.push(`@group(0) @binding(${inputs.length + position}) var<storage, read_write> output${position}: array<${this.layout(dtype).storage}>;`));
        return lines;
    }

    // Rounds a value calculated for a dtype to the values the dtype can hold. Native dtypes
    // need nothing; narrow integers wrap or saturate; narrow floats and codebooks round.
    round(expression, dtype) {
        const { rounding } = this.layout(dtype);
        if (rounding === null) {
            return expression;
        }
        switch (rounding.kind) {
            case "wrap":
                // WGSL wants parentheses where arithmetic meets shifts and bit operations.
                return rounding.signed
                    ? `(((${expression}) << ${32 - rounding.bits}u) >> ${32 - rounding.bits}u)`
                    : `((${expression}) & ${2 ** rounding.bits - 1}u)`;
            case "clamp":
                return `clamp(${expression}, ${rounding.min}i, ${rounding.max}i)`;
            default: {
                if (!this.#helpers.has(dtype)) {
                    const name = `round${this.#helpers.size}`;
                    this.#helper(dtype, name, rounding.kind === "float" ? floatRounding(name, rounding) : tableRounding(name, rounding));
                }
                return `${this.#helpers.get(dtype).name}(${expression})`;
            }
        }
    }

    // quantize's code of an f32 quotient, as an f32 (see QUANTIZE_F32).
    quantize(quotient, smallest, largest) {
        return `${this.#helper("quantizeF32", "quantizeF32", QUANTIZE_F32)}(${quotient}, ${smallest}.0, ${largest}.0)`;
    }

    // The sigmoid of an f32 value.
    sigmoid(expression) {
        return `${this.#helper("sigmoidF32", "sigmoidF32", SIGMOID_F32)}(${expression})`;
    }

    // The tanh of an f32 value (see TANH_F32).
    tanh(expression) {
        return `${this.#helper("tanhF32", "tanhF32", TANH_F32)}(${expression})`;
    }

    // A call of a function of math.js (powF32, erfF32, ...) with arguments, which it adds once.
    math(name, ...args) {
        return `${this.#helper(name, name, MATH[name])}(${args.join(", ")})`;
    }

    // The larger of two values of a compute type; for f32, as Math.max finds it.
    max(a, b, type) {
        return type === "f32" ? `${this.#helper("maxF32", "maxF32", MAX_F32)}(${a}, ${b})` : `max(${a}, ${b})`;
    }

    // The smaller of two values of a compute type; for f32, as Math.min finds it.
    min(a, b, type) {
        return type === "f32" ? `${this.#helper("minF32", "minF32", MIN_F32)}(${a}, ${b})` : `min(${a}, ${b})`;
    }

    // relu of a value of a compute type; for f32 with NaN and -0 kept, as on the host (see
    // RELU_F32).
    relu(x, type) {
        switch (type) {
            case "f32":
                return `${this.#helper("reluF32", "reluF32", RELU_F32)}(${x})`;
            case "i32":
                return `max(${x}, 0i)`;
            default:
                return x;
        }
    }

    // Adds a helper function to the shader once.
    #helper(key, name, source) {
        if (!this.#helpers.has(key)) {
            this.#helpers.set(key, { name, source });
        }
        return this.#helpers.get(key).name;
    }

    /**
     * A value of dtype `from` (in the type it is calculated in) as another compute type, exactly
     * where that type holds it. `expression` must be an identifier or a read: it may be used
     * twice. Floats convert to integers as a typed array stores them: rounded toward zero and
     * wrapped, NaN and infinities as 0.
     */
    widen(expression, from, to) {
        const source = this.computeOf(from);
        if (source === to) {
            return expression;
        }
        switch (to) {
            case "f32":
                // WGSL may round an integer beyond 2^24 either way; the host rounds to nearest.
                // The two 16-bit halves convert exactly, and their sum is rounded once.
                return from === "bool"
                    ? `f32(${expression})`
                    : `(f32(${expression} >> 16u) * 65536.0 + f32(${expression} & 65535${source === "u32" ? "u" : "i"}))`;
            case "i32":
                return source === "u32"
                    ? `bitcast<i32>(${expression})`
                    : `bitcast<i32>(${this.#helper("wrapToU32", "wrapToU32", WRAP_TO_U32)}(${expression}))`;
            default:
                return source === "i32"
                    ? `bitcast<u32>(${expression})`
                    : `${this.#helper("wrapToU32", "wrapToU32", WRAP_TO_U32)}(${expression})`;
        }
    }

    /**
     * Converts a value of one dtype to another, as castValues() in core/dtype/values.js does: to bool,
     * anything but zero is true; to a native integer, truncated and wrapped; to a packed dtype,
     * rounded to its nearest value and saturated.
     */
    convert(expression, from, to) {
        if (to === "bool") {
            if (from === "bool") {
                return expression;
            }
            // NaN counts as true. Tested on the bits, because WGSL may assume that there is no NaN.
            return this.computeOf(from) === "f32"
                ? `select(0u, 1u, (bitcast<u32>(${expression}) & 0x7fffffffu) != 0u)`
                : `select(0u, 1u, ${expression} != ${ZERO[this.computeOf(from)]})`;
        }
        const target = this.layout(to);
        if (target.rounding?.kind === "clamp") {
            const { min, max } = target.rounding;
            const source = this.computeOf(from);
            if (source === "f32") {
                // Rounded half to even, then saturated; NaN becomes 0.
                return `select(clamp(i32(round(${expression})), ${min}i, ${max}i), 0i, (bitcast<u32>(${expression}) & 0x7fffffffu) > 0x7f800000u)`;
            }
            return `clamp(${source === "u32" ? `i32(min(${expression}, 2147483647u))` : expression}, ${min}i, ${max}i)`;
        }
        return this.round(this.widen(expression, from, target.compute), to);
    }

    // A workgroup variable read alike by every invocation, as WGSL's uniformity analysis wants it
    // where a barrier depends on it ("vulkan"'s Shader has no such method: its compiler checks no
    // uniformity, and reads the variable).
    uniformLoad(name) {
        return `workgroupUniformLoad(&${name})`;
    }

    // The whole source: what the shader enables (f16, and subgroups where `lines` call their
    // functions), its helper functions, then `lines`.
    source(lines) {
        const enables = [...(this.#usesF16 ? ["enable f16;"] : []), ...(lines.some((line) => SUBGROUP_CALL.test(line)) ? ["enable subgroups;"] : [])];
        const head = enables.length > 0 ? [...enables, ""] : [];
        const helpers = [...this.#helpers.values()].flatMap((helper) => [helper.source, ""]);
        return [...head, ...helpers, ...lines].join("\n");
    }
}
