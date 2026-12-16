// The Shader of the "vulkan" backend: builds the WGSL of one compute shader for a device, as the
// "webgpu" backend's does (../../webgpu/wgsl/shader.js), whose helper functions it shares, and
// which the backend's compiler turns into SPIR-V (../wgsl/). What differs is how Vulkan holds
// dtypes (../dtypes.js): in their own widths, float64 too, which is calculated in f64 with the
// helpers of math64.js; 8- and 16-bit integers are read into 32 bits and written back, float16
// into f32.

import { getDType } from "../../../core/dtype/index.js";
import { MAX_F32, MIN_F32, QUANTIZE_F32, RELU_F32, SIGMOID_F32, TANH_F32, WRAP_TO_U32 } from "../../webgpu/wgsl/functions.js";
import { MATH } from "../../webgpu/wgsl/math.js";
import { floatRounding, tableRounding } from "../../webgpu/wgsl/rounding.js";
import { layoutOf } from "../dtypes.js";
import { isNaNOf } from "./f64.js";
import { MATH64 } from "./math64.js";

// The zero of each type that values are calculated in.
export const ZERO = { "f64": "f64(0.0)", "f32": "0.0", "i32": "0i", "u32": "0u" };

// Invocations per workgroup of the generated kernels.
export const WORKGROUP = 256;

const isFloat = (type) => type === "f32" || type === "f64";

export class Shader {
    #target;
    #helpers = new Map();

    /** `target`: the device's ({ float64, float16, int16, int8, maxWorkgroups, ... }). */
    constructor(target) {
        this.#target = target;
    }

    // Workgroups per dimension of a grid (at most WebGPU's limit: device/target.js).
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
        return found;
    }

    // The type a dtype is calculated in: f64, f32, i32 or u32.
    computeOf(dtype) {
        return this.layout(dtype).compute;
    }

    // A buffer element of a dtype, as the type it is calculated in: bfloat16's u16, the top half of
    // an f32's bits, shifted up into them.
    load(expression, dtype) {
        const { storage, compute, topHalf } = this.layout(dtype);
        if (topHalf) {
            return `bitcast<f32>(u32(${expression}) << 16u)`;
        }
        return storage === compute ? expression : `${compute}(${expression})`;
    }

    // Element `index` of a packed input (`array`, values of `bits` bits of an integer dtype, packed
    // into 32-bit words), as the type the dtype is calculated in.
    unpacked(array, index, bits, dtype) {
        const raw = `((${array}[(${index}) / ${32 / bits}u] >> (((${index}) % ${32 / bits}u) * ${bits}u)) & ${2 ** bits - 1}u)`;
        if (getDType(dtype).signed) {
            return `(bitcast<i32>(${raw} << ${32 - bits}u) >> ${32 - bits}u)`;
        }
        return this.computeOf(dtype) === "i32" ? `i32(${raw})` : raw;
    }

    // A calculated value of a dtype (already rounded to it), as its buffer holds it: of bfloat16,
    // the top half of its bits, which the rounding leaves the bottom half of as 0.
    store(expression, dtype) {
        const { storage, compute, topHalf } = this.layout(dtype);
        if (topHalf) {
            return `u16(bitcast<u32>(${expression}) >> 16u)`;
        }
        return storage === compute ? expression : `${storage}(${expression})`;
    }

    // The bindings of inputs and outputs of these dtypes; an input in `packed` (position -> bits)
    // holds its values packed into 32-bit words.
    buffers(inputs, outputs, packed = new Map()) {
        const lines = inputs.map((dtype, position) => `@group(0) @binding(${position}) var<storage, read> input${position}: array<${packed.has(position) ? "u32" : this.layout(dtype).storage}>;`);
        outputs.forEach((dtype, position) => lines.push(`@group(0) @binding(${inputs.length + position}) var<storage, read_write> output${position}: array<${this.layout(dtype).storage}>;`));
        return lines;
    }

    // Rounds a value calculated for a dtype to the values the dtype can hold, as WebGPU's does.
    round(expression, dtype) {
        const { rounding } = this.layout(dtype);
        if (rounding === null) {
            return expression;
        }
        switch (rounding.kind) {
            case "wrap":
                return rounding.signed
                    ? `(((${expression}) << ${32 - rounding.bits}u) >> ${32 - rounding.bits}u)`
                    : `((${expression}) & ${2 ** rounding.bits - 1}u)`;
            case "clamp":
                return `clamp(${expression}, ${rounding.min}i, ${rounding.max}i)`;
            default: {
                const key = getDType(dtype).name;
                if (!this.#helpers.has(key)) {
                    const name = `round${this.#helpers.size}`;
                    this.#helper(key, name, rounding.kind === "float" ? floatRounding(name, rounding) : tableRounding(name, rounding));
                }
                return `${this.#helpers.get(key).name}(${expression})`;
            }
        }
    }

    // quantize's code of a quotient of f32 or f64, as that float.
    quantize(quotient, smallest, largest, type) {
        return type === "f64"
            ? `${this.math64("quantizeF64")}(${quotient}, f64(${smallest}.0), f64(${largest}.0))`
            : `${this.#helper("quantizeF32", "quantizeF32", QUANTIZE_F32)}(${quotient}, ${smallest}.0, ${largest}.0)`;
    }

    sigmoid(expression, type = "f32") {
        return type === "f64" ? `${this.math64("sigmoidF64")}(${expression})` : `${this.#helper("sigmoidF32", "sigmoidF32", SIGMOID_F32)}(${expression})`;
    }

    tanh(expression, type = "f32") {
        return type === "f64" ? `${this.math64("tanhF64")}(${expression})` : `${this.#helper("tanhF32", "tanhF32", TANH_F32)}(${expression})`;
    }

    // A call of a function of WebGPU's math.js (powF32, ...) or of math64.js (powF64, ...).
    math(name, ...args) {
        const fn = name.endsWith("F64") ? this.math64(name) : this.#helper(name, name, MATH[name]);
        return `${fn}(${args.join(", ")})`;
    }

    // The name of a function of math64.js, added once with those it calls.
    math64(name) {
        const { source, uses = [] } = MATH64[name];
        uses.forEach((used) => this.math64(used));
        return this.#helper(name, name, source);
    }

    // The larger of two values of a compute type; of floats, as Math.max finds it.
    max(a, b, type) {
        if (type === "f64") {
            return `${this.math64("maxF64")}(${a}, ${b})`;
        }
        return type === "f32" ? `${this.#helper("maxF32", "maxF32", MAX_F32)}(${a}, ${b})` : `max(${a}, ${b})`;
    }

    min(a, b, type) {
        if (type === "f64") {
            return `${this.math64("minF64")}(${a}, ${b})`;
        }
        return type === "f32" ? `${this.#helper("minF32", "minF32", MIN_F32)}(${a}, ${b})` : `min(${a}, ${b})`;
    }

    // relu of a value of a compute type; of floats with NaN and -0 kept, as on the host.
    relu(x, type) {
        switch (type) {
            case "f64":
                return `${this.math64("reluF64")}(${x})`;
            case "f32":
                return `${this.#helper("reluF32", "reluF32", RELU_F32)}(${x})`;
            case "i32":
                return `max(${x}, 0i)`;
            default:
                return x;
        }
    }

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
            case "f64":
                // Every f32, i32 and u32 is an f64, exactly; a subnormal f32 made from its bits.
                return source === "f32" ? `${this.math64("f32ToF64")}(${expression})` : `f64(${expression})`;
            case "f32":
                if (source === "f64") {
                    return `f32(${expression})`;
                }
                // f32 of an integer beyond 2^24 rounds to nearest from its 16-bit halves, as WGSL's.
                return from === "bool"
                    ? `f32(${expression})`
                    : `(f32(${expression} >> 16u) * 65536.0 + f32(${expression} & 65535${source === "u32" ? "u" : "i"}))`;
            case "i32":
                return source === "u32" ? `bitcast<i32>(${expression})` : `bitcast<i32>(${this.#wrap(expression, source)})`;
            default:
                return source === "i32" ? `bitcast<u32>(${expression})` : this.#wrap(expression, source);
        }
    }

    // A float of f32 or f64 to u32 as ToUint32 makes it.
    #wrap(expression, type) {
        return type === "f64" ? `${this.math64("wrapF64ToU32")}(${expression})` : `${this.#helper("wrapToU32", "wrapToU32", WRAP_TO_U32)}(${expression})`;
    }

    /**
     * Converts a value of one dtype to another, as castValues() in core/dtype/values.js does: to
     * bool, anything but zero is true (NaN too); to a native integer, truncated and wrapped; to a
     * packed dtype, rounded to its nearest value and saturated.
     */
    convert(expression, from, to) {
        const source = this.computeOf(from);
        if (to === "bool") {
            if (from === "bool") {
                return expression;
            }
            if (source === "f64") {
                return `select(0u, 1u, (bitcast<u64>(${expression}) & 0x7fffffffffffffff) != 0)`;
            }
            return source === "f32"
                ? `select(0u, 1u, (bitcast<u32>(${expression}) & 0x7fffffffu) != 0u)`
                : `select(0u, 1u, ${expression} != ${ZERO[source]})`;
        }
        const target = this.layout(to);
        if (target.rounding?.kind === "clamp") {
            const { min, max } = target.rounding;
            if (isFloat(source)) {
                // Rounded half to even, then saturated (the conversion saturates); NaN becomes 0.
                return `select(clamp(i32(round(${expression})), ${min}i, ${max}i), 0i, ${isNaNOf(expression, source)})`;
            }
            return `clamp(${source === "u32" ? `i32(min(${expression}, 2147483647u))` : expression}, ${min}i, ${max}i)`;
        }
        // A float64 to a narrow float: to float32 (finite ones within its range), then to the dtype.
        if (source === "f64" && target.compute === "f32" && target.rounding !== null) {
            return this.round(`${this.math64("f64ToF32Saturated")}(${expression})`, to);
        }
        return this.round(this.widen(expression, from, target.compute), to);
    }

    // The whole source: its helper functions, then `lines`.
    source(lines) {
        const helpers = [...this.#helpers.values()].flatMap((helper) => [helper.source, ""]);
        return [...helpers, ...lines].join("\n");
    }
}
