// The built-in functions of the WGSL compiler: each from its arguments (values) to a value, as
// instructions of GLSL.std.450 or of SPIR-V itself. Arguments meet at one type first, as WGSL's
// overloads take them (an abstract literal becomes the other arguments' type). GLSL.std.450
// calculates exp, log, pow, the trigonometric functions and the like only in 16 and 32 bits: of
// f64 they are refused, and the backend's own float64 functions stand in (kernels/math64.js). The
// atomics and the fence of the device's scope are atomics.js's.

import { Glsl, MemorySemantics, Op, Scope } from "../spirv/enums.js";
import { ATOMICS } from "./atomics.js";
import { barrierSemantics, coerce, materialize, meet, typeOf, valueOf } from "./builder.js";
import { WgslError } from "./lexer.js";
import { boolsLike, splat } from "./operators.js";
import { BOOL, concrete, I32, isBool, isFloat, scalarOf, U32, withScalar } from "./types.js";

// The functions of floats alone, by their GLSL.std.450 instruction; those of 16 and 32 bits only
// are marked.
const FLOAT_ONLY = {
    "floor": [Glsl.Floor], "ceil": [Glsl.Ceil], "trunc": [Glsl.Trunc], "round": [Glsl.RoundEven], "fract": [Glsl.Fract],
    "sqrt": [Glsl.Sqrt], "inverseSqrt": [Glsl.InverseSqrt], "fma": [Glsl.Fma], "mix": [Glsl.FMix], "step": [Glsl.Step],
    "smoothstep": [Glsl.SmoothStep], "length": [Glsl.Length, "scalar"], "distance": [Glsl.Distance, "scalar"],
    "normalize": [Glsl.Normalize], "cross": [Glsl.Cross],
    "exp": [Glsl.Exp, "narrow"], "exp2": [Glsl.Exp2, "narrow"], "log": [Glsl.Log, "narrow"], "log2": [Glsl.Log2, "narrow"],
    "sin": [Glsl.Sin, "narrow"], "cos": [Glsl.Cos, "narrow"], "tan": [Glsl.Tan, "narrow"], "tanh": [Glsl.Tanh, "narrow"],
    "sinh": [Glsl.Sinh, "narrow"], "cosh": [Glsl.Cosh, "narrow"], "asin": [Glsl.Asin, "narrow"], "acos": [Glsl.Acos, "narrow"],
    "atan": [Glsl.Atan, "narrow"], "atan2": [Glsl.Atan2, "narrow"], "pow": [Glsl.Pow, "narrow"]
};

// min, max and clamp: by float, signed and unsigned.
const BY_KIND = {
    "min": [Glsl.FMin, Glsl.SMin, Glsl.UMin],
    "max": [Glsl.FMax, Glsl.SMax, Glsl.UMax],
    "clamp": [Glsl.FClamp, Glsl.SClamp, Glsl.UClamp]
};

const glsl = (context, number, type, ...ids) => ({ type, "id": context.f.result(Op.ExtInst, typeOf(context, type), context.module.glsl(), number, ...ids) });

// The arguments met at one concrete type: [type, ids].
function together(context, args) {
    const reads = args.map((arg) => valueOf(context, arg));
    const type = concrete(reads.map((read) => read.type).reduce(meet));
    return [type, reads.map((read) => materialize(context, coerce(context, read, type)))];
}

// round() of f64 from floor(), exact for every double: halves to even, and x's sign where the
// result is 0 (-0.25 gives -0), as RoundEven. Not GLSL.std.450's RoundEven, which lavapipe (Mesa
// 25.0) gets wrong for f64: 1.5 gave 1 beside some values in the same vector, 2 beside others.
function roundF64(context, type, x) {
    const { f } = context;
    const t = typeOf(context, type);
    const bools = typeOf(context, boolsLike(type));
    const constant = (value) => splat(context, type, value);
    const floor = glsl(context, Glsl.Floor, type, x).id;
    const fraction = f.result(Op.FSub, t, x, floor);
    const tie = f.result(Op.FOrdEqual, bools, fraction, constant(0.5));
    const odd = f.result(Op.FOrdNotEqual, bools, f.result(Op.FMul, t, glsl(context, Glsl.Floor, type, f.result(Op.FMul, t, floor, constant(0.5))).id, constant(2)), floor);
    const up = f.result(Op.LogicalOr, bools, f.result(Op.FOrdGreaterThan, bools, fraction, constant(0.5)), f.result(Op.LogicalAnd, bools, tie, odd));
    const rounded = f.result(Op.Select, t, up, f.result(Op.FAdd, t, floor, constant(1)), floor);
    const zero = f.result(Op.FOrdEqual, bools, rounded, constant(0));
    return { type, "id": f.result(Op.Select, t, zero, f.result(Op.FMul, t, x, constant(0)), rounded) };
}

function floatFunction(context, name, args) {
    const [number, limit] = FLOAT_ONLY[name];
    const [type, ids] = together(context, args);
    if (!isFloat(type)) {
        throw new WgslError(`${name}() takes floats, not ${type.name}.`);
    }
    if (name === "round" && scalarOf(type).width === 64) {
        return roundF64(context, type, ids[0]);
    }
    if (limit === "narrow" && scalarOf(type).width === 64) {
        throw new WgslError(`${name}() has no f64 version in SPIR-V (GLSL.std.450): a function of the backend's calculates it.`);
    }
    return glsl(context, number, limit === "scalar" ? scalarOf(type) : type, ...ids);
}

function kindFunction(context, name, args) {
    const [type, ids] = together(context, args);
    const [float, signed, unsigned] = BY_KIND[name];
    if (isBool(type)) {
        throw new WgslError(`${name}() takes numbers, not ${type.name}.`);
    }
    return glsl(context, isFloat(type) ? float : (scalarOf(type).signed ? signed : unsigned), type, ...ids);
}

const BUILTINS = {
    "abs": (context, args) => {
        const [type, [id]] = together(context, args);
        if (isFloat(type)) {
            return glsl(context, Glsl.FAbs, type, id);
        }
        return scalarOf(type).signed ? glsl(context, Glsl.SAbs, type, id) : { type, id };
    },
    "sign": (context, args) => {
        const [type, [id]] = together(context, args);
        if (isFloat(type)) {
            return glsl(context, Glsl.FSign, type, id);
        }
        return scalarOf(type).signed ? glsl(context, Glsl.SSign, type, id) : glsl(context, Glsl.UMin, type, id, splat(context, type, 1n));
    },
    "ldexp": (context, [x, exponent]) => {
        const [type, [id]] = together(context, [x]);
        return glsl(context, Glsl.Ldexp, type, id, materialize(context, coerce(context, exponent, withScalar(type, I32))));
    },
    // select(f, t, condition): t where the condition holds.
    "select": (context, [otherwise, then, condition]) => {
        const [type, [f, t]] = together(context, [otherwise, then]);
        const c = materialize(context, coerce(context, condition, valueOf(context, condition).type.kind === "vector" ? boolsLike(type) : BOOL));
        return { type, "id": context.f.result(Op.Select, typeOf(context, type), c, t, f) };
    },
    "dot": (context, args) => {
        const [type, [a, b]] = together(context, args);
        const element = scalarOf(type);
        if (isFloat(type)) {
            return { "type": element, "id": context.f.result(Op.Dot, typeOf(context, element), a, b) };
        }
        const product = context.f.result(Op.IMul, typeOf(context, type), a, b);
        let sum = context.f.result(Op.CompositeExtract, typeOf(context, element), product, 0);
        for (let k = 1; k < type.count; k++) {
            sum = context.f.result(Op.IAdd, typeOf(context, element), sum, context.f.result(Op.CompositeExtract, typeOf(context, element), product, k));
        }
        return { "type": element, "id": sum };
    },
    "any": (context, [x]) => reduceBools(context, x, Op.Any),
    "all": (context, [x]) => reduceBools(context, x, Op.All),
    "countOneBits": (context, args) => integerOp(context, args, Op.BitCount),
    "reverseBits": (context, args) => integerOp(context, args, Op.BitReverse),
    "firstTrailingBit": (context, args) => {
        const [type, [id]] = together(context, args);
        return glsl(context, Glsl.FindILsb, type, id);
    },
    "firstLeadingBit": (context, args) => {
        const [type, [id]] = together(context, args);
        return glsl(context, scalarOf(type).signed ? Glsl.FindSMsb : Glsl.FindUMsb, type, id);
    },
    "extractBits": (context, [e, offset, count]) => {
        const [type, [id]] = together(context, [e]);
        const bits = [offset, count].map((arg) => materialize(context, coerce(context, arg, U32)));
        return { type, "id": context.f.result(scalarOf(type).signed ? Op.BitFieldSExtract : Op.BitFieldUExtract, typeOf(context, type), id, ...bits) };
    },
    "insertBits": (context, [e, newbits, offset, count]) => {
        const [type, [a, b]] = together(context, [e, newbits]);
        const bits = [offset, count].map((arg) => materialize(context, coerce(context, arg, U32)));
        return { type, "id": context.f.result(Op.BitFieldInsert, typeOf(context, type), a, b, ...bits) };
    },
    "workgroupBarrier": (context) => barrier(context, MemorySemantics.WorkgroupMemory),
    // The compiler's own, for kernels of the matrix units (the subgroups of the devices with them can
    // shuffle: device/properties.js): a barrier of the subgroup's invocations for workgroup memory,
    // which orders what they exchange there; and the value of the invocation whose index differs
    // from this one's by `mask` (a bitwise exclusive or), WGSL's subgroupShuffleXor.
    "subgroupBarrier": (context) => barrier(context, MemorySemantics.WorkgroupMemory, Scope.Subgroup),
    "subgroupShuffleXor": (context, [value, mask]) => {
        const read = valueOf(context, value);
        if (read.type?.kind !== "scalar" || read.type.scalar === "bool" || read.type.width !== 32) {
            throw new WgslError("subgroupShuffleXor takes a number of 32 bits and a u32.");
        }
        context.module.used.add("shuffle");
        const { m } = context.module;
        const id = context.f.result(Op.GroupNonUniformShuffleXor, typeOf(context, read.type), m.constant(typeOf(context, U32), Scope.Subgroup), materialize(context, read), materialize(context, coerce(context, mask, U32)));
        return { "type": read.type, id };
    },
    "storageBarrier": (context) => barrier(context, MemorySemantics.UniformMemory),
    ...ATOMICS
};

function reduceBools(context, x, opcode) {
    const read = valueOf(context, x);
    if (read.type.kind !== "vector") {
        return read;
    }
    return { "type": BOOL, "id": context.f.result(opcode, typeOf(context, BOOL), materialize(context, read)) };
}

function integerOp(context, args, opcode) {
    const [type, [id]] = together(context, args);
    return { type, "id": context.f.result(opcode, typeOf(context, type), id) };
}

// A barrier of the workgroup's invocations (or the subgroup's), for memory of the semantics given.
function barrier(context, memory, scope = Scope.Workgroup) {
    const { m } = context.module;
    const uint = typeOf(context, U32);
    context.f.emit(Op.ControlBarrier, m.constant(uint, scope), m.constant(uint, scope), m.constant(uint, barrierSemantics(context, memory)));
    return { "type": null };
}

/** True if a name is a built-in function's. */
export const isBuiltin = (name) => Object.hasOwn(BUILTINS, name) || Object.hasOwn(FLOAT_ONLY, name) || Object.hasOwn(BY_KIND, name);

/** A call of a built-in function with its arguments (values). */
export function callBuiltin(context, name, args) {
    if (Object.hasOwn(FLOAT_ONLY, name)) {
        return floatFunction(context, name, args);
    }
    if (Object.hasOwn(BY_KIND, name)) {
        return kindFunction(context, name, args);
    }
    return BUILTINS[name](context, args);
}
