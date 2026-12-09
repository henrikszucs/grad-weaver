// How the modules of fused groups (elementwise-text.js) read their inputs and write their results:
// float32 numbers as f32x4 lanes, bools (a byte each) as lanes' masks (all ones, or 0). An input
// is "same" (of the result's shape), "single" (one value for every element) or "broadcast" (of a
// shape that broadcasts to the result's, as broadcastMap() in ops/reference/util.js maps it): its
// element for element i is then a sum over the runs of dimensions it does not repeat, each
// ((i / D) % S) * T, D being the elements of the result inside the run, S the run's and T the
// input's inside it. Four elements from n, a multiple of 4, are then four elements of the input
// one after the other where its innermost run is the result's with S a multiple of 4, one element
// where every D is a multiple of 4, and are read one at a time otherwise.

import { sameShape, sizeOf } from "../../core/graph/shape.js";

export const ZERO = "(v128.const i32x4 0 0 0 0)";
const BIT = "(v128.const i32x4 1 1 1 1)";

/**
 * The runs of dimensions along which an input of shape `input` does not repeat, as it broadcasts
 * to `result`: [{ D, S, T, outer }], `outer` where nothing is outside the run (no remainder).
 */
function runsOf(input, result) {
    const padded = [...new Array(result.length - input.length).fill(1), ...input];
    const runs = [];
    result.forEach((size, d) => {
        if (size === 1) {
            return;
        }
        const kept = padded[d] !== 1;
        if (runs.length > 0 && runs.at(-1).kept === kept) {
            runs.at(-1).size *= size;
        } else {
            runs.push({ kept, size });
        }
    });
    const found = [];
    let [D, T] = [1, 1];
    for (let r = runs.length - 1; r >= 0; r--) {
        if (runs[r].kept) {
            found.unshift({ D, "S": runs[r].size, T, "outer": r === 0 });
            T *= runs[r].size;
        }
        D *= runs[r].size;
    }
    return found;
}

/**
 * How a group reads an input of `shape` and `dtype` for a result of `resultShape`: { dtype, kind },
 * kind "same", "single" or "broadcast", which has its `runs` (see runsOf()) and how it reads four
 * elements (`fours`: "next", "one", or "each" lane on its own).
 */
export function operandOf(shape, dtype, resultShape) {
    if (sameShape(shape, resultShape)) {
        return { dtype, "kind": "same" };
    }
    if (sizeOf(shape) === 1) {
        return { dtype, "kind": "single" };
    }
    const runs = runsOf(shape, resultShape);
    const [inner] = runs.slice(-1);
    const fours = inner.D === 1 && inner.T === 1 && inner.S % 4 === 0 ? "next" : (runs.every((run) => run.D % 4 === 0) ? "one" : "each");
    return { dtype, "kind": "broadcast", runs, fours };
}

// The input's element for element `i` (an i32 expression) of a broadcast input.
function indexOf(runs, i) {
    return runs.map(({ D, S, T, outer }) => {
        let term = D === 1 ? i : `(i32.div_u ${i} (i32.const ${D}))`;
        term = outer ? term : `(i32.rem_u ${term} (i32.const ${S}))`;
        return T === 1 ? term : `(i32.mul ${term} (i32.const ${T}))`;
    }).reduce((sum, term) => `(i32.add ${sum} ${term})`);
}

// The address of element `i` of an array at $a<k> of a dtype: 4 bytes a float32, 1 a bool.
const address = (k, dtype, i) => (dtype === "bool" ? `(i32.add (local.get $a${k}) ${i})` : `(i32.add (local.get $a${k}) (i32.shl ${i} (i32.const 2)))`);

// One element as every lane: a float32 number, or a bool's mask.
const splat = (k, dtype, i) => (dtype === "float32" ? `(f32x4.splat (f32.load ${address(k, dtype, i)}))` : `(i32x4.ne (i32x4.splat (i32.load8_u ${address(k, dtype, i)})) ${ZERO})`);

// Four elements from `i` one after the other.
function four(k, dtype, i) {
    if (dtype === "float32") {
        return `(v128.load ${address(k, dtype, i)})`;
    }
    return `(i32x4.ne (i8x16.shuffle 0 16 16 16 1 16 16 16 2 16 16 16 3 16 16 16 (v128.load32_zero ${address(k, dtype, i)}) ${ZERO}) ${ZERO})`;
}

// The element of each lane on its own: of elements `indices` (i32 expressions).
function each(k, dtype, indices) {
    const shape = dtype === "float32" ? "f32x4" : "i32x4";
    const element = (i) => (dtype === "float32" ? `(f32.load ${address(k, dtype, i)})` : `(i32.load8_u ${address(k, dtype, i)})`);
    let text = `(${shape}.splat ${element(indices[0])})`;
    for (let lane = 1; lane < indices.length; lane++) {
        text = `(${shape}.replace_lane ${lane} ${text} ${element(indices[lane])})`;
    }
    return dtype === "float32" ? text : `(i32x4.ne ${text} ${ZERO})`;
}

/**
 * The text that reads input k (an operand, see operandOf()) for `lanes` elements from $n: 4, or
 * 1 (in every lane). A single value is read before the loop (singleText()).
 */
export function loadText(k, operand, lanes) {
    const { dtype, kind } = operand;
    const n = "(local.get $n)";
    if (kind === "same") {
        return lanes === 4 ? four(k, dtype, n) : splat(k, dtype, n);
    }
    const { runs, fours } = operand;
    if (lanes === 1 || fours === "one") {
        return splat(k, dtype, indexOf(runs, n));
    }
    if (fours === "next") {
        return four(k, dtype, indexOf(runs, n));
    }
    return each(k, dtype, [0, 1, 2, 3].map((lane) => indexOf(runs, `(i32.add ${n} (i32.const ${lane}))`)));
}

// The text that reads a single value, input k, into every lane.
export const singleText = (k, operand) => splat(k, operand.dtype, "(i32.const 0)");

// The text that writes `value` (a v128) to `lanes` elements from $n of output k (its address $a<k>).
export function storeText(k, dtype, lanes, value) {
    const at = address(k, dtype, "(local.get $n)");
    if (dtype === "float32") {
        return lanes === 4 ? `(v128.store ${at} ${value})` : `(f32.store ${at} (f32x4.extract_lane 0 ${value}))`;
    }
    const bits = `(v128.and ${value} ${BIT})`;
    return lanes === 4
        ? `(v128.store32_lane 0 ${at} (i8x16.shuffle 0 4 8 12 0 0 0 0 0 0 0 0 0 0 0 0 ${bits} ${bits}))`
        : `(i32.store8 ${at} (i32x4.extract_lane 0 ${bits}))`;
}
