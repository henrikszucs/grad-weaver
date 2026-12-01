// The WebAssembly text of the reduction kernels (reduceSum, reduceMean, reduceMax, reduceMaxGrad):
// one module per op and dtype, with a function per block width. x is seen as groups by elements
// (reduce.js windowsOf()): group (o, c) is channel c of outer index o, whose up to two kept blocks
// of axes, (k1, k2), are at x + k1 * SK1 + k2 * SK2; its elements, (r1, r2) in the order they are
// in x, are r1 * SR1 + r2 * SR2 further on (strides in bytes); a group's result is element
// o * lanes + c of the reduced tensor. The channels of a block are the lanes of SIMD values: a
// block of 16 float32 channels (8 float64) is four values, so that each row of a reduction over
// leading axes reads whole cache lines; then blocks of one value, then of one channel.
//
// A function computes the outer indices [oFirst, oLast), channels [cFirst, cLast) (whole blocks).
// Each group's sum is added in doubles from +0, its elements in order, and rounded once, as the
// "js" kernels and the reference add them (reduceMean divides it by the elements' count, n,
// first); its largest element is found with the dtype's max, which is Math.max's (NaN if there is
// one, +0 above -0); reduceMaxGrad counts each group's largest elements in doubles, and gives each
// element the gradient times 0 or 1, divided by the count, rounded after each, in the dtype's own
// arithmetic, which for one operation on float32 values is exactly Math.fround of the double
// result. So the results are those of the "js" kernels, bit for bit.

import { range } from "./block-text.js";

const get = (name) => `(local.get $${name})`;

// The block widths, in channels, of each op and dtype: the widest first, the last 1.
export function widthsOf(op, dtype) {
    const lanes = dtype === "float32" ? 4 : 2;
    return op === "reduceMaxGrad" ? [lanes, 1] : [4 * lanes, lanes, 1];
}

// The values of a block of `width` channels of `dtype`: `vectors` SIMD values (none: one plain
// value), each of `lanes` channels, with their loads and stores at an address and the arithmetic.
function blockOf(dtype, width) {
    const f32 = dtype === "float32";
    const scalar = f32 ? "f32" : "f64";
    const size = f32 ? 4 : 8;
    const lanes = 16 / size;
    const vector = width > 1;
    const shape = f32 ? "f32x4" : "f64x2";
    return {
        size,
        "count": vector ? width / lanes : 1,
        "type": vector ? "v128" : scalar,
        "sumType": vector ? "v128" : "f64",
        // The parts of a sum of value k: float32 lanes 0 and 1, and 2 and 3, are a pair of doubles each.
        "parts": vector && f32 ? 2 : 1,
        "load": (address, k) => (vector ? `(v128.load offset=${16 * k} align=${size} ${address})` : `(${scalar}.load ${address})`),
        "store": (address, k, value) => (vector ? `(v128.store offset=${16 * k} align=${size} ${address} ${value})` : `(${scalar}.store ${address} ${value})`),
        "op": (name, ...args) => `(${vector ? shape : scalar}.${name} ${args.join(" ")})`,
        "splat": (value) => (vector ? `(${shape}.splat ${value})` : value),
        "constant": (value) => `(${scalar}.const ${value})`,
        // Adds a value (in $w) to its sum's parts $<sum><k>_<part>, in double precision.
        "accumulate": (sum, k) => {
            const add = (part, term) => `(local.set $${sum}${k}_${part} (${vector ? "f64x2" : "f64"}.add ${get(`${sum}${k}_${part}`)} ${term}))`;
            if (!f32) {
                return [add(0, get("w"))];
            }
            if (!vector) {
                return [add(0, `(f64.promote_f32 ${get("w")})`)];
            }
            return [
                add(0, `(f64x2.promote_low_f32x4 ${get("w")})`),
                add(1, `(f64x2.promote_low_f32x4 (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 ${get("w")} ${get("w")}))`)
            ];
        },
        // A sum, divided by $n where `mean`, rounded to the dtype.
        "total": (sum, k, mean) => {
            const part = (index) => (mean ? `(${vector ? "f64x2" : "f64"}.div ${get(`${sum}${k}_${index}`)} ${get("n")})` : get(`${sum}${k}_${index}`));
            if (!f32) {
                return part(0);
            }
            if (!vector) {
                return `(f32.demote_f64 ${part(0)})`;
            }
            return `(i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (f32x4.demote_f64x2_zero ${part(0)}) (f32x4.demote_f64x2_zero ${part(1)}))`;
        },
        // 0 where y > x, 1 elsewhere (also where either is NaN), as `y > x ? 0 : 1`.
        "indicator": (y, x) => (vector
            ? `(v128.bitselect (${shape}.splat (${scalar}.const 0)) (${shape}.splat (${scalar}.const 1)) (${shape}.gt ${y} ${x}))`
            : `(select (${scalar}.const 0) (${scalar}.const 1) (${scalar}.gt ${y} ${x}))`),
        "zero": () => (vector ? "(v128.const i32x4 0 0 0 0)" : "(f64.const 0)")
    };
}

// A loop over a group's elements, in order: `body` with $p at each, in x.
function elements(label, body) {
    return [
        `(local.set $p1 ${get("xc")})`,
        `(local.set $i1 ${get("R1")})`,
        `(block $${label}1Done (loop $${label}1`,
        `  (br_if $${label}1Done (i32.eqz ${get("i1")}))`,
        `  (local.set $p ${get("p1")})`,
        `  (local.set $i2 ${get("R2")})`,
        `  (block $${label}2Done (loop $${label}2`,
        `    (br_if $${label}2Done (i32.eqz ${get("i2")}))`,
        ...body.map((line) => `    ${line}`),
        `    (local.set $p (i32.add ${get("p")} ${get("SR2")}))`,
        `    (local.set $i2 (i32.sub ${get("i2")} (i32.const 1)))`,
        `    (br $${label}2)))`,
        `  (local.set $p1 (i32.add ${get("p1")} ${get("SR1")}))`,
        `  (local.set $i1 (i32.sub ${get("i1")} (i32.const 1)))`,
        `  (br $${label}1)))`
    ];
}

// What each op does with a block of channels at $xc in x and $rc bytes into the reduced tensors
// (the result, or reduceMaxGrad's y and g): its instructions, and the names of its locals of the
// block's type and of the sums' type.
const BODIES = {
    "reduceSum": (b) => sumBody(b, false),
    "reduceMean": (b) => sumBody(b, true),
    "reduceMax": (b) => {
        const ks = range(b.count);
        const smallest = b.splat(b.constant("-inf"));
        return {
            "lines": [
                ...ks.map((k) => `(local.set $a${k} ${smallest})`),
                ...elements("max", ks.map((k) => `(local.set $a${k} ${b.op("max", get(`a${k}`), b.load(get("p"), k))})`)),
                ...ks.map((k) => b.store(`(i32.add ${get("out")} ${get("rc")})`, k, get(`a${k}`)))
            ],
            "values": ks.map((k) => `a${k}`),
            "sums": []
        };
    },
    // The gradient of reduceMax: the result is at $p plus $delta (out - x).
    "reduceMaxGrad": (b) => {
        const ks = range(b.count);
        const indicator = (k) => b.indicator(get(`y${k}`), b.load(get("p"), k));
        return {
            "lines": [
                ...ks.flatMap((k) => [
                    `(local.set $y${k} ${b.load(`(i32.add ${get("y")} ${get("rc")})`, k)})`,
                    `(local.set $g${k} ${b.load(`(i32.add ${get("g")} ${get("rc")})`, k)})`,
                    ...range(b.parts).map((part) => `(local.set $s${k}_${part} ${b.zero()})`)
                ]),
                ...elements("count", ks.flatMap((k) => [`(local.set $w ${indicator(k)})`, ...b.accumulate("s", k)])),
                ...ks.map((k) => `(local.set $t${k} ${b.total("s", k, false)})`),
                ...elements("share", ks.map((k) => b.store(`(i32.add ${get("p")} ${get("delta")})`, k, b.op("div", b.op("mul", get(`g${k}`), indicator(k)), get(`t${k}`)))))
            ],
            "values": ks.flatMap((k) => [`y${k}`, `g${k}`, `t${k}`]),
            "sums": ks.flatMap((k) => range(b.parts).map((part) => `s${k}_${part}`))
        };
    }
};

// reduceSum, or reduceMean (`mean`).
function sumBody(b, mean) {
    const ks = range(b.count);
    return {
        "lines": [
            ...ks.flatMap((k) => range(b.parts).map((part) => `(local.set $s${k}_${part} ${b.zero()})`)),
            ...elements("sum", ks.flatMap((k) => [`(local.set $w ${b.load(get("p"), k)})`, ...b.accumulate("s", k)])),
            ...ks.map((k) => b.store(`(i32.add ${get("out")} ${get("rc")})`, k, b.total("s", k, mean)))
        ],
        "values": [],
        "sums": ks.flatMap((k) => range(b.parts).map((part) => `s${k}_${part}`))
    };
}

// The i32 parameters of every function: the range, the operands' addresses, the outer index's
// second block's size, the strides in bytes, and the channels; then an f64, the elements' count
// (reduceMean's n).
export const PARAMS = ["oFirst", "oLast", "cFirst", "cLast", "x", "out", "y", "g", "K2", "SK1", "SK2", "R1", "SR1", "R2", "SR2", "lanes"];

// The function "block<width>" of an op.
function blockFunction(op, dtype, width) {
    const b = blockOf(dtype, width);
    const body = BODIES[op](b);
    const locals = [
        ...["o", "c", "k1", "xo", "ro", "xc", "rc", "p", "p1", "i1", "i2", "delta"].map((name) => `(local $${name} i32)`),
        `(local $n ${b.sumType})`,
        `(local $w ${b.type})`,
        ...body.values.map((name) => `(local $${name} ${b.type})`),
        ...body.sums.map((name) => `(local $${name} ${b.sumType})`)
    ];
    return `(func (export "block${width}") ${PARAMS.map((name) => `(param $${name} i32)`).join(" ")} (param $count f64)
    ${locals.join(" ")}
    (local.set $n ${width > 1 ? `(f64x2.splat ${get("count")})` : get("count")})
    (local.set $delta (i32.sub ${get("out")} ${get("x")}))
    (local.set $o ${get("oFirst")})
    (block $outerDone (loop $outer
      (br_if $outerDone (i32.ge_u ${get("o")} ${get("oLast")}))
      (local.set $k1 (i32.div_u ${get("o")} ${get("K2")}))
      (local.set $xo (i32.add ${get("x")} (i32.add (i32.mul ${get("k1")} ${get("SK1")}) (i32.mul (i32.sub ${get("o")} (i32.mul ${get("k1")} ${get("K2")})) ${get("SK2")}))))
      (local.set $ro (i32.mul (i32.mul ${get("o")} ${get("lanes")}) (i32.const ${b.size})))
      (local.set $c ${get("cFirst")})
      (block $channelsDone (loop $channels
        (br_if $channelsDone (i32.ge_u ${get("c")} ${get("cLast")}))
        (local.set $xc (i32.add ${get("xo")} (i32.mul ${get("c")} (i32.const ${b.size}))))
        (local.set $rc (i32.add ${get("ro")} (i32.mul ${get("c")} (i32.const ${b.size}))))
        ${body.lines.join("\n        ")}
        (local.set $c (i32.add ${get("c")} (i32.const ${width})))
        (br $channels)))
      (local.set $o (i32.add ${get("o")} (i32.const 1)))
      (br $outer)))
  )`;
}

/**
 * The text of a reduction module:
 * - op:     "reduceSum", "reduceMean", "reduceMax" or "reduceMaxGrad"
 * - dtype:  "float32" or "float64", of every operand and the result
 * - shared: true if the device's memory is shared with worker threads
 */
export function reduceModuleText({ op, dtype, shared }) {
    return `(module
  (import "env" "memory" (memory 1 65536${shared ? " shared" : ""}))
  ${widthsOf(op, dtype).map((width) => blockFunction(op, dtype, width)).join("\n  ")})`;
}
