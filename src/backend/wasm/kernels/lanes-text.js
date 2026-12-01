// The parts of the WebAssembly text of the normalization kernels (normalize-text.js) that work on a
// block of groups: L groups, one to each lane of a SIMD value (f32x4 for float32, f64x2 for
// float64), or one group as plain f32 or f64 values. How an operand's lanes are loaded and stored,
// the dtype's arithmetic on them, and each group's state: its sums, in doubles (two f64x2 values
// for four float32 lanes), and the values made of them, kept in locals or in scratch memory.
//
// An operand's element for element j of group g is at <name> + g * <name>A + j * <name>B (bytes);
// the instructions read it at $p<name>, the address of the block's first group.

import { range } from "./block-text.js";

const get = (name) => `(local.get $${name})`;

// The groups of a block in the SIMD functions: 4 float32 values to a v128, 2 float64 ones.
export const lanesOfDType = (dtype) => (dtype === "float32" ? 4 : 2);

/**
 * The bytes of a group's state in scratch memory, of `sums` and `values` (names): 8 for each sum,
 * the dtype's size for each value. A block of L groups keeps its state in L times that, from
 * state + g * bytes, laid out for SIMD loads (see lanesOf()).
 */
export const stateBytes = (dtype, { sums, values }) => sums.length * 8 + values.length * (dtype === "float32" ? 4 : 8);

/**
 * The instructions of a block of `lanes` groups of `dtype`. `modes` says how each operand's lanes
 * are loaded and stored: "same" (one value for all lanes, splat), "next" (the lanes next to each
 * other: one SIMD load) or "strided" (each lane on its own, <name>A bytes apart, from the offsets
 * $<name><k>). `state` is { sums, values, memory }: the names of the group's sums and values, in
 * locals ($<sum><part>, $<value>) or, where `memory` is true, in scratch memory at $q.
 */
export function lanesOf(dtype, lanes, modes, state) {
    const f32 = dtype === "float32";
    const scalar = f32 ? "f32" : "f64";
    const size = f32 ? 4 : 8;
    const shape = f32 ? "f32x4" : "f64x2";
    const vector = lanes > 1;
    const prefix = vector ? shape : scalar;
    const sumPrefix = vector ? "f64x2" : "f64";
    // The sums' parts: float32 lanes 0 and 1, and 2 and 3, are a pair of doubles each.
    const parts = vector && f32 ? 2 : 1;
    const lane = (name, k) => (k === 0 ? get(`p${name}`) : `(i32.add ${get(`p${name}`)} ${get(`${name}${k}`)})`);
    const loadScalar = (address) => `(${scalar}.load ${address})`;
    // Where each part of the state is, in memory: its byte offset from $q.
    const offsets = new Map();
    let bytes = 0;
    for (const sum of state.sums) {
        for (const part of range(parts)) {
            offsets.set(`${sum}${part}`, bytes);
            bytes += vector ? 16 : 8;
        }
    }
    for (const value of state.values) {
        offsets.set(value, bytes);
        bytes += vector ? 16 : size;
    }
    const read = (name, type) => (state.memory ? `(${vector ? "v128" : type}.load offset=${offsets.get(name)} ${get("q")})` : get(name));
    const write = (name, type, value) => (state.memory ? `(${vector ? "v128" : type}.store offset=${offsets.get(name)} ${get("q")} ${value})` : `(local.set $${name} ${value})`);
    const sumPart = (sum, part) => read(`${sum}${part}`, "f64");
    const setSumPart = (sum, part, value) => write(`${sum}${part}`, "f64", value);
    return {
        lanes,
        "type": vector ? "v128" : scalar,
        "sumType": vector ? "v128" : "f64",
        // The locals of the state, where it is kept in locals.
        "stateLocals": () => (state.memory ? [] : [
            ...state.sums.flatMap((sum) => range(parts).map((part) => `(local $${sum}${part} ${vector ? "v128" : "f64"})`)),
            ...state.values.map((value) => `(local $${value} ${vector ? "v128" : scalar})`)
        ]),
        "op": (name, ...args) => `(${prefix}.${name} ${args.join(" ")})`,
        // The lanes' offsets from the first, for operands read by stride: $<name><k>.
        "offsets": (names) => (vector ? names.filter((name) => modes[name] === "strided").flatMap((name) => range(lanes).slice(1).map((k) => `(local.set $${name}${k} (i32.mul ${get(`${name}A`)} (i32.const ${k})))`)) : []),
        "offsetLocals": (names) => (vector ? names.filter((name) => modes[name] === "strided").flatMap((name) => range(lanes).slice(1).map((k) => `(local $${name}${k} i32)`)) : []),
        "load": (name) => {
            if (!vector) {
                return loadScalar(get(`p${name}`));
            }
            if (modes[name] === "same") {
                return `(${shape}.splat ${loadScalar(get(`p${name}`))})`;
            }
            if (modes[name] === "next") {
                return `(v128.load align=${size} ${get(`p${name}`)})`;
            }
            return range(lanes).slice(1).reduce((value, k) => `(${shape}.replace_lane ${k} ${value} ${loadScalar(lane(name, k))})`, `(${shape}.splat ${loadScalar(lane(name, 0))})`);
        },
        // Stores a value of the lanes (through $v where each lane is stored on its own).
        "store": (name, value) => {
            if (!vector) {
                return [`(${scalar}.store ${get(`p${name}`)} ${value})`];
            }
            if (modes[name] === "next") {
                return [`(v128.store align=${size} ${get(`p${name}`)} ${value})`];
            }
            return [`(local.set $v ${value})`, ...range(lanes).map((k) => `(v128.store${8 * size}_lane align=${size} ${k} ${lane(name, k)} ${get("v")})`)];
        },
        // A value of the group's state, and an instruction that sets it.
        "value": (name) => read(name, scalar),
        "setValue": (name, value) => write(name, scalar, value),
        "zero": (sum) => range(parts).map((part) => setSumPart(sum, part, vector ? "(v128.const i32x4 0 0 0 0)" : "(f64.const 0)")),
        // Adds a value of the lanes to a sum, each lane in double precision (through $w).
        "accumulate": (sum, value) => {
            const add = (part, term) => setSumPart(sum, part, `(${sumPrefix}.add ${sumPart(sum, part)} ${term})`);
            if (!f32) {
                return [add(0, value)];
            }
            if (!vector) {
                return [add(0, `(f64.promote_f32 ${value})`)];
            }
            return [
                `(local.set $w ${value})`,
                add(0, `(f64x2.promote_low_f32x4 ${get("w")})`),
                add(1, `(f64x2.promote_low_f32x4 (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 ${get("w")} ${get("w")}))`)
            ];
        },
        // A sum divided by the group's size ($n), rounded to the dtype.
        "average": (sum) => {
            const quotient = (part) => `(${sumPrefix}.div ${sumPart(sum, part)} ${get("n")})`;
            if (!f32) {
                return quotient(0);
            }
            if (!vector) {
                return `(f32.demote_f64 ${quotient(0)})`;
            }
            return `(i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (f32x4.demote_f64x2_zero ${quotient(0)}) (f32x4.demote_f64x2_zero ${quotient(1)}))`;
        },
        // The group's size as a double, in every lane.
        "count": () => (vector ? `(f64x2.splat (f64.convert_i32_u ${get("size")}))` : `(f64.convert_i32_u ${get("size")})`),
        // epsilon (an f64 parameter) rounded to the dtype, in every lane.
        "epsilon": () => {
            const rounded = f32 ? `(f32.demote_f64 ${get("epsilon")})` : get("epsilon");
            return vector ? `(${shape}.splat ${rounded})` : rounded;
        },
        "one": () => (vector ? `(${shape}.splat (${scalar}.const 1))` : `(${scalar}.const 1)`)
    };
}
