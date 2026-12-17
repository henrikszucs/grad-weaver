// The instructions of GLSL.std.450 that the compiler calls (OpExtInst), in PTX, component by
// component: rounding (cvt with its rounding modifier), absolute values and signs, square roots,
// min, max and clamp, fma; exp and log in f32 by PTX's ex2 and lg2 (approximations within what
// SPIR-V allows of them: the kernels' exact math is the WGSL helpers' own), their subnormal
// numbers flushed (.ftz), as NVIDIA's Vulkan driver flushes them: without it, ptxas scaled each
// ex2's argument and result around it, four instructions more, a fifth of attention's loop; and
// ldexp, exact.

import { Glsl } from "../../vulkan/spirv/enums.js";
import { opType, scalarOf } from "./types.js";

const I32 = { "kind": "int", "width": 32, "signed": true };
const LOG2_E = "0f3FB8AA3B";
const LN_2 = "0f3F317218";
const ROUNDING = { [Glsl.RoundEven]: "rni", [Glsl.Trunc]: "rzi", [Glsl.Floor]: "rmi", [Glsl.Ceil]: "rpi" };
const MIN_MAX = { [Glsl.FMin]: ["min", null], [Glsl.FMax]: ["max", null], [Glsl.UMin]: ["min", false], [Glsl.UMax]: ["max", false], [Glsl.SMin]: ["min", true], [Glsl.SMax]: ["max", true] };
const CLAMP = { [Glsl.FClamp]: null, [Glsl.UClamp]: false, [Glsl.SClamp]: true };

// ldexp: x times 2^n exactly, as musl's scalbn: n brought into the exponent's range in at most
// two steps on either side, each multiplication exact but for the last, which rounds once.
function ldexp(w, scalar, x, n) {
    const wide = scalar.width === 64;
    const [bias, top, low, step] = wide ? [1023, 1023, -1022, 969] : [127, 127, -126, 102];
    const [twoTop, twoLow] = wide ? ["0d7FE0000000000000", "0d0360000000000000"] : ["0f7F000000", "0f0C800000"];
    const of = opType(scalar);
    const y = w.reg(scalar);
    const e = w.reg(I32);
    const p = w.reg({ "kind": "bool" });
    w.emit(`mov.${of} ${y}, ${x};`);
    w.emit(`mov.b32 ${e}, ${n};`);
    for (let k = 0; k < 2; k++) {
        w.emit(`setp.gt.s32 ${p}, ${e}, ${top};`);
        w.emit(`@${p} mul.rn.${of} ${y}, ${y}, ${twoTop};`);
        w.emit(`@${p} sub.s32 ${e}, ${e}, ${top};`);
    }
    w.emit(`min.s32 ${e}, ${e}, ${top};`);
    for (let k = 0; k < 2; k++) {
        w.emit(`setp.lt.s32 ${p}, ${e}, ${low};`);
        w.emit(`@${p} mul.rn.${of} ${y}, ${y}, ${twoLow};`);
        w.emit(`@${p} add.s32 ${e}, ${e}, ${step};`);
    }
    w.emit(`max.s32 ${e}, ${e}, ${low};`);
    w.emit(`add.s32 ${e}, ${e}, ${bias};`);
    const scale = w.reg(scalar);
    if (wide) {
        const bits = w.reg({ "kind": "int", "width": 64, "signed": false });
        w.emit(`cvt.u64.u32 ${bits}, ${e};`);
        w.emit(`shl.b64 ${bits}, ${bits}, 52;`);
        w.emit(`mov.b64 ${scale}, ${bits};`);
    } else {
        w.emit(`shl.b32 ${e}, ${e}, 23;`);
        w.emit(`mov.b32 ${scale}, ${e};`);
    }
    const out = w.reg(scalar);
    w.emit(`mul.rn.${of} ${out}, ${y}, ${scale};`);
    return out;
}

// One component of an instruction, from its operands' registers.
function component(w, instruction, scalar, args) {
    const of = opType(scalar);
    const out = w.reg(scalar);
    const [a, b, c] = args;
    if (Object.hasOwn(ROUNDING, instruction)) {
        w.emit(`cvt.${ROUNDING[instruction]}.${of}.${of} ${out}, ${a};`);
    } else if (Object.hasOwn(MIN_MAX, instruction)) {
        const [name, signed] = MIN_MAX[instruction];
        w.emit(`${name}.${signed === null ? of : opType(scalar, signed)} ${out}, ${a}, ${b};`);
    } else if (Object.hasOwn(CLAMP, instruction)) {
        const signed = CLAMP[instruction];
        const typed = signed === null ? of : opType(scalar, signed);
        w.emit(`max.${typed} ${out}, ${a}, ${b};`);
        w.emit(`min.${typed} ${out}, ${out}, ${c};`);
    } else {
        switch (instruction) {
            case Glsl.FAbs:
            case Glsl.SAbs:
                w.emit(`abs.${instruction === Glsl.FAbs ? of : opType(scalar, true)} ${out}, ${a};`);
                break;
            case Glsl.SSign: {
                const [positive, negative] = [w.reg({ "kind": "bool" }), w.reg({ "kind": "bool" })];
                w.emit(`setp.gt.s32 ${positive}, ${a}, 0;`);
                w.emit(`setp.lt.s32 ${negative}, ${a}, 0;`);
                w.emit(`selp.s32 ${out}, 1, 0, ${positive};`);
                w.emit(`@${negative} mov.s32 ${out}, -1;`);
                break;
            }
            case Glsl.Fract: {
                w.emit(`cvt.rmi.${of}.${of} ${out}, ${a};`);
                w.emit(`sub.rn.${of} ${out}, ${a}, ${out};`);
                break;
            }
            case Glsl.Sqrt:
                w.emit(`sqrt.rn.${of} ${out}, ${a};`);
                break;
            case Glsl.InverseSqrt:
                w.emit(`rsqrt.approx.${of} ${out}, ${a};`);
                break;
            case Glsl.Fma:
                w.emit(`fma.rn.${of} ${out}, ${a}, ${b}, ${c};`);
                break;
            case Glsl.Exp:
                w.emit(`mul.rn.f32 ${out}, ${a}, ${LOG2_E};`);
                w.emit(`ex2.approx.ftz.f32 ${out}, ${out};`);
                break;
            case Glsl.Exp2:
                w.emit(`ex2.approx.ftz.f32 ${out}, ${a};`);
                break;
            case Glsl.Log:
                w.emit(`lg2.approx.ftz.f32 ${out}, ${a};`);
                w.emit(`mul.rn.f32 ${out}, ${out}, ${LN_2};`);
                break;
            case Glsl.Log2:
                w.emit(`lg2.approx.ftz.f32 ${out}, ${a};`);
                break;
            case Glsl.Ldexp:
                return ldexp(w, scalar, a, b);
            default:
                throw new Error(`SPIR-V to PTX: no GLSL.std.450 instruction ${instruction}.`);
        }
    }
    return out;
}

/** An OpExtInst of GLSL.std.450: the result's registers. */
export function glsl(w, scope, { type, operands }) {
    const resultType = w.module.types.get(type);
    const [, instruction, ...ids] = operands;
    const args = ids.map((id) => w.value(scope, id));
    const count = args[0].regs.length;
    return Array.from({ "length": count }, (_, k) => component(w, instruction, scalarOf(resultType), args.map((arg) => arg.regs[arg.regs.length === 1 ? 0 : k])));
}
