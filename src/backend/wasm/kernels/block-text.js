// The parts that the WebAssembly text of the "wasm" kernels' blocks share (products, convolutions):
// a block of R rows by C columns of a result is summed in locals, two columns to a SIMD value
// (f64x2, $s<r>_<g>), or one f64 ($s<r>_0) where C is 1, so that each value read feeds several
// multiply-adds; each element in doubles, from +0, its terms in the order the caller adds them,
// and rounded to the dtype once, when it is stored (with dense's and conv2dBias's epilogue: then
// the bias added and rounded, then relu, as their decompositions store each step). The names the
// parts use: $bp, the address of the b values of a term (C columns, contiguous or by $o<column>
// offsets); $ap<r>, of row r's a value; $cp, of row r's results; $bq, of the bias of the block's
// first column.

import { demoteHalves, promoteHalves, range, ZERO } from "./text.js";

// The block shapes of a module, the exports "block<R>x<C>": whole blocks, then the columns and
// rows left over.
export const BLOCKS = [[4, 8], [4, 2], [4, 1], [1, 8], [1, 2], [1, 1]];

// The block sizes along a block's rows (pixels, input channels) and its columns.
export const ROWS = [4, 1];
export const COLUMNS = [8, 2, 1];

/**
 * The ranges of whole blocks that cover an axis of `count`: [size, start, end] for each of
 * `sizes` (largest first, the last 1) that has some.
 */
export function rangesOf(count, sizes) {
    const ranges = [];
    let start = 0;
    for (const size of sizes) {
        const end = size === 1 ? count : start + Math.floor((count - start) / size) * size;
        if (end > start) {
            ranges.push([size, start, end]);
        }
        start = end;
    }
    return ranges;
}

// What a dtype's values are loaded, widened and stored with; `single`: float32 values summed in
// float32 (a product's accumulate "float32"), four to a SIMD value ($s<r>_<q>, f32x4), or one f32
// where C is 1, each product and each addition rounded as the reference's Math.fround() rounds.
export function numbers(dtype, single = false) {
    const f32 = dtype === "float32";
    return {
        "size": f32 ? 4 : 8,
        "load": (address, offset = 0) => `(${f32 ? "f32" : "f64"}.load offset=${offset} ${address})`,
        "widen": (value) => (f32 && !single ? `(f64.promote_f32 ${value})` : value),
        f32,
        "single": f32 && single
    };
}

// The SIMD values (or the one scalar, where C is 1) that hold C columns of a row's sums or of b.
const groupsOf = (C, n) => (C === 1 ? 1 : (n.single ? Math.ceil(C / 4) : C / 2));

// The b values of one k, for C columns, into $bv<g> (pairs of columns, or quads where they are
// summed in float32) or $bs (one column).
export function loadB(C, contiguous, n) {
    if (C === 1) {
        return [`(local.set $bs ${n.widen(n.load("(local.get $bp)"))})`];
    }
    if (n.single) {
        const at = (column) => (contiguous || column === 0 ? "(local.get $bp)" : `(i32.add (local.get $bp) (local.get $o${column}))`);
        if (contiguous) {
            return C === 2 ? ["(local.set $bv0 (v128.load64_zero align=4 (local.get $bp)))"] : range(C / 4).map((q) => `(local.set $bv${q} (v128.load offset=${16 * q} align=4 (local.get $bp)))`);
        }
        // Column c at bp + o<c>: up to four scalars to a quad.
        return range(groupsOf(C, n)).map((q) => {
            const columns = range(Math.min(4, C - 4 * q)).map((lane) => 4 * q + lane);
            let value = `(f32x4.splat ${n.load(at(columns[0]))})`;
            for (const [lane, column] of columns.entries()) {
                if (lane > 0) {
                    value = `(f32x4.replace_lane ${lane} ${value} ${n.load(at(column))})`;
                }
            }
            return `(local.set $bv${q} ${value})`;
        });
    }
    if (!contiguous) {
        // Column c at bp + o<c> (o0 = 0): two scalars to a pair.
        const at = (column) => (column === 0 ? "(local.get $bp)" : `(i32.add (local.get $bp) (local.get $o${column}))`);
        return range(C / 2).map((g) => `(local.set $bv${g} (f64x2.replace_lane 1 (f64x2.splat ${n.widen(n.load(at(2 * g)))}) ${n.widen(n.load(at(2 * g + 1)))}))`);
    }
    if (!n.f32) {
        return range(C / 2).map((g) => `(local.set $bv${g} (v128.load offset=${16 * g} align=8 (local.get $bp)))`);
    }
    if (C === 2) {
        return ["(local.set $bv0 (f64x2.promote_low_f32x4 (v128.load64_zero align=4 (local.get $bp))))"];
    }
    // Four float32 columns at a time, widened to two pairs.
    const [low, high] = promoteHalves("(local.get $bw)");
    return range(C / 4).flatMap((q) => [
        `(local.set $bw (v128.load offset=${16 * q} align=4 (local.get $bp)))`,
        `(local.set $bv${2 * q} ${low})`,
        `(local.set $bv${2 * q + 1} ${high})`
    ]);
}

// Row r's multiply-adds of one k: its a value (at `address`, by default $ap<r>) times the b
// values, added to its sums.
export function multiplyAdd(r, C, n, address = `(local.get $ap${r})`, offset = 0) {
    const a = n.widen(n.load(address, offset));
    if (n.single) {
        if (C === 1) {
            return [`(local.set $s${r}_0 (f32.add (local.get $s${r}_0) (f32.mul ${a} (local.get $bs))))`];
        }
        return [
            `(local.set $av (f32x4.splat ${a}))`,
            ...range(groupsOf(C, n)).map((q) => `(local.set $s${r}_${q} (f32x4.add (local.get $s${r}_${q}) (f32x4.mul (local.get $av) (local.get $bv${q}))))`)
        ];
    }
    if (C === 1) {
        return [`(local.set $s${r}_0 (f64.add (local.get $s${r}_0) (f64.mul ${a} (local.get $bs))))`];
    }
    return [
        `(local.set $av (f64x2.splat ${a}))`,
        ...range(C / 2).map((g) => `(local.set $s${r}_${g} (f64x2.add (local.get $s${r}_${g}) (f64x2.mul (local.get $av) (local.get $bv${g}))))`)
    ];
}

// relu of a value in $e (a SIMD value of `shape` lanes, or a scalar of `type`): 0 where it is
// below 0, the value itself otherwise (also -0 and NaN), as the reference's `x < 0 ? 0 : x`.
const reluVector = (shape) => `(v128.bitselect ${ZERO} (local.get $e) (${shape}.lt (local.get $e) ${ZERO}))`;
const reluScalar = (type) => `(select (${type}.const 0) (local.get $es) (${type}.lt (local.get $es) (${type}.const 0)))`;

// Row r's stores, at $cp, with the epilogue: null, "bias" or "relu" (bias, then relu).
export function store(r, C, n, epilogue) {
    const sum = (g) => `(local.get $s${r}_${g})`;
    if (C === 1) {
        const type = n.f32 ? "f32" : "f64";
        const value = n.f32 && !n.single ? `(f32.demote_f64 ${sum(0)})` : sum(0);
        if (epilogue === null) {
            return [`(${type}.store (local.get $cp) ${value})`];
        }
        return [
            `(local.set $es (${type}.add ${value} (${type}.load (local.get $bq))))`,
            `(${type}.store (local.get $cp) ${epilogue === "relu" ? reluScalar(type) : "(local.get $es)"})`
        ];
    }
    // SIMD values to store, each with its byte offset and the bias it adds: float32 sums are
    // rounded and packed four (or two) to a value, float64 ones stored as they are.
    let values;
    if (n.single) {
        values = C === 2
            ? [{ "value": sum(0), "offset": 0, "bias": "(v128.load64_zero align=4 (local.get $bq))", "write": "v128.store64_lane", "align": 4 }]
            : range(C / 4).map((q) => ({ "value": sum(q), "offset": 16 * q, "bias": `(v128.load offset=${16 * q} align=4 (local.get $bq))`, "write": "v128.store", "align": 4 }));
    } else if (!n.f32) {
        values = range(C / 2).map((g) => ({ "value": sum(g), "offset": 16 * g, "bias": `(v128.load offset=${16 * g} align=8 (local.get $bq))`, "write": "v128.store", "align": 8 }));
    } else if (C === 2) {
        values = [{ "value": `(f32x4.demote_f64x2_zero ${sum(0)})`, "offset": 0, "bias": "(v128.load64_zero align=4 (local.get $bq))", "write": "v128.store64_lane", "align": 4 }];
    } else {
        values = range(C / 4).map((q) => ({
            "value": demoteHalves(sum(2 * q), sum(2 * q + 1)),
            "offset": 16 * q,
            "bias": `(v128.load offset=${16 * q} align=4 (local.get $bq))`,
            "write": "v128.store",
            "align": 4
        }));
    }
    const shape = n.f32 ? "f32x4" : "f64x2";
    return values.flatMap(({ value, offset, bias, write, align }) => {
        const lane = write === "v128.store64_lane" ? " 0" : "";
        const target = `${write} offset=${offset} align=${align}${lane} (local.get $cp)`;
        if (epilogue === null) {
            return [`(${target} ${value})`];
        }
        return [
            `(local.set $e (${shape}.add ${value} ${bias}))`,
            `(${target} ${epilogue === "relu" ? reluVector(shape) : "(local.get $e)"})`
        ];
    });
}

// The locals that the parts use, for a block of R rows by C columns of `n`'s dtype; `addresses`
// are more i32 locals of the caller's.
export function blockLocals(R, C, n, addresses) {
    const names = ["bp", "cp", "bq", ...range(R).map((r) => `ap${r}`), ...range(C).slice(1).map((column) => `o${column}`), ...addresses];
    const locals = names.map((name) => `(local $${name} i32)`);
    const scalar = n.single ? "f32" : "f64";
    const sumType = C === 1 ? scalar : "v128";
    locals.push(...range(R).flatMap((r) => range(groupsOf(C, n)).map((g) => `(local $s${r}_${g} ${sumType})`)));
    locals.push(C === 1 ? `(local $bs ${scalar})` : `(local $av v128) (local $bw v128) (local $e v128) ${range(groupsOf(C, n)).map((g) => `(local $bv${g} v128)`).join(" ")}`);
    locals.push(`(local $es ${n.f32 ? "f32" : "f64"})`);
    return locals.join(" ");
}

// Sets every sum of a block to +0.
export function zeroSums(R, C, n = { "single": false }) {
    const zero = C === 1 ? `(${n.single ? "f32" : "f64"}.const 0)` : ZERO;
    return range(R).flatMap((r) => range(groupsOf(C, n)).map((g) => `(local.set $s${r}_${g} ${zero})`));
}

// Sets $o<column> = column * stride (bytes) for b's columns read by stride, where C > 1.
export function columnOffsets(C, stride) {
    return range(C).slice(1).map((column) => `(local.set $o${column} (i32.mul ${stride} (i32.const ${column})))`);
}
