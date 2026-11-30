// The WebAssembly text of the matrix products (matmul, matmulTransposed, dense): one module per
// variant, with a function per block shape. A block of R rows by C columns of the result is summed
// in locals, two columns to a SIMD value (f64x2), so that each value read feeds several
// multiply-adds. Each element gets its additions as the "js" kernels and the reference give them:
// in doubles, from +0, k ascending, rounded to the dtype once, when it is stored (dense: then the
// bias added and rounded, then relu, as its decomposition stores each step). So the results are
// bit for bit those of the reference.
//
// A block function computes, for products p < count, rows [rowStart, rowEnd) in steps of R and
// columns [colStart, colEnd) in steps of C (the caller gives ranges of whole blocks):
//     c[p][i][j] = sum over k < inner of a[p][i][k] * b[p][k][j]
// with a[p][i][k] at a + p * aStep + i * ais + k * aks, b[p][k][j] at b + p * bStep + k * bks +
// j * bjs, c[p][i][j] at c + p * cStep + i * cs + j * size: byte addresses and strides, so that an
// operand is read as it is, or transposed where it is.

const range = (n) => Array.from({ "length": n }, (_, index) => index);

// The block shapes of a module, the exports "block<R>x<C>": whole blocks, then the columns and
// rows left over.
export const BLOCKS = [[4, 8], [4, 2], [4, 1], [1, 8], [1, 2], [1, 1]];

const PARAMS = ["a", "ais", "aks", "b", "bks", "bjs", "c", "cs", "bias", "inner", "rowStart", "rowEnd", "colStart", "colEnd", "count", "aStep", "bStep", "cStep"];

// What a dtype's values are loaded, widened and stored with.
function numbers(dtype) {
    const f32 = dtype === "float32";
    return {
        "size": f32 ? 4 : 8,
        "load": (address, offset = 0) => `(${f32 ? "f32" : "f64"}.load offset=${offset} ${address})`,
        "widen": (value) => (f32 ? `(f64.promote_f32 ${value})` : value),
        f32
    };
}

// The b values of one k, for C columns, into $bv<g> (pairs of columns) or $bs (one column).
function loadB(C, contiguous, n) {
    if (C === 1) {
        return [`(local.set $bs ${n.widen(n.load("(local.get $bp)"))})`];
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
    return range(C / 4).flatMap((q) => [
        `(local.set $bw (v128.load offset=${16 * q} align=4 (local.get $bp)))`,
        `(local.set $bv${2 * q} (f64x2.promote_low_f32x4 (local.get $bw)))`,
        `(local.set $bv${2 * q + 1} (f64x2.promote_low_f32x4 (i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 (local.get $bw) (local.get $bw))))`
    ]);
}

// Row r's multiply-adds of one k: its a value times the b values, added to its sums.
function multiplyAdd(r, C, n) {
    const a = n.widen(n.load(`(local.get $ap${r})`));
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
const reluVector = (shape) => `(v128.bitselect (v128.const i32x4 0 0 0 0) (local.get $e) (${shape}.lt (local.get $e) (v128.const i32x4 0 0 0 0)))`;
const reluScalar = (type) => `(select (${type}.const 0) (local.get $es) (${type}.lt (local.get $es) (${type}.const 0)))`;

// Row r's stores, at $cp, with the epilogue: null, "bias" or "relu" (bias, then relu).
function store(r, C, n, epilogue) {
    const sum = (g) => `(local.get $s${r}_${g})`;
    if (C === 1) {
        const type = n.f32 ? "f32" : "f64";
        const value = n.f32 ? `(f32.demote_f64 ${sum(0)})` : sum(0);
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
    if (!n.f32) {
        values = range(C / 2).map((g) => ({ "value": sum(g), "offset": 16 * g, "bias": `(v128.load offset=${16 * g} align=8 (local.get $bq))`, "write": "v128.store", "align": 8 }));
    } else if (C === 2) {
        values = [{ "value": `(f32x4.demote_f64x2_zero ${sum(0)})`, "offset": 0, "bias": "(v128.load64_zero align=4 (local.get $bq))", "write": "v128.store64_lane", "align": 4 }];
    } else {
        values = range(C / 4).map((q) => ({
            "value": `(i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (f32x4.demote_f64x2_zero ${sum(2 * q)}) (f32x4.demote_f64x2_zero ${sum(2 * q + 1)}))`,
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

// The function of blocks of R rows by C columns.
function blockFunction(R, C, contiguous, n, epilogue) {
    const sums = range(R).flatMap((r) => range(Math.max(C / 2, 1)).map((g) => `$s${r}_${g}`));
    const sumType = C === 1 ? "f64" : "v128";
    const locals = [
        "p", "i", "j", "k", "aBase", "bBase", "cBase", "bp", "cp", "bq", ...range(R).map((r) => `ap${r}`), ...range(C).slice(1).map((column) => `o${column}`)
    ].map((name) => `(local $${name} i32)`);
    locals.push(...sums.map((name) => `(local ${name} ${sumType})`));
    locals.push(C === 1 ? "(local $bs f64)" : `(local $av v128) (local $bw v128) (local $e v128) ${range(C / 2).map((g) => `(local $bv${g} v128)`).join(" ")}`);
    locals.push(`(local $es ${n.f32 ? "f32" : "f64"})`);
    const zero = C === 1 ? "(f64.const 0)" : "(v128.const i32x4 0 0 0 0)";
    const offsets = contiguous ? [] : range(C).slice(1).map((column) => `(local.set $o${column} (i32.mul (local.get $bjs) (i32.const ${column})))`);
    const get = (name) => `(local.get $${name})`;
    // Each row's address in the result, then its stores.
    const stores = range(R).flatMap((r) => [
        `(local.set $cp (i32.add ${get("cBase")} (i32.add (i32.mul (i32.add ${get("i")} (i32.const ${r})) ${get("cs")}) (i32.mul ${get("j")} (i32.const ${n.size})))))`,
        ...store(r, C, n, epilogue)
    ]);
    return `(func (export "block${R}x${C}") ${PARAMS.map((name) => `(param $${name} i32)`).join(" ")}
    ${locals.join(" ")}
    ${offsets.join("\n    ")}
    (local.set $p (i32.const 0))
    (block $productsDone (loop $products
      (br_if $productsDone (i32.ge_u ${get("p")} ${get("count")}))
      (local.set $aBase (i32.add ${get("a")} (i32.mul ${get("p")} ${get("aStep")})))
      (local.set $bBase (i32.add ${get("b")} (i32.mul ${get("p")} ${get("bStep")})))
      (local.set $cBase (i32.add ${get("c")} (i32.mul ${get("p")} ${get("cStep")})))
      (local.set $i ${get("rowStart")})
      (block $rowsDone (loop $rows
        (br_if $rowsDone (i32.ge_u ${get("i")} ${get("rowEnd")}))
        (local.set $j ${get("colStart")})
        (block $columnsDone (loop $columns
          (br_if $columnsDone (i32.ge_u ${get("j")} ${get("colEnd")}))
          ${sums.map((name) => `(local.set ${name} ${zero})`).join("\n          ")}
          ${range(R).map((r) => `(local.set $ap${r} (i32.add ${get("aBase")} (i32.mul (i32.add ${get("i")} (i32.const ${r})) ${get("ais")})))`).join("\n          ")}
          (local.set $bp (i32.add ${get("bBase")} (i32.mul ${get("j")} ${get("bjs")})))
          (local.set $k ${get("inner")})
          (block $kDone (loop $ks
            (br_if $kDone (i32.eqz ${get("k")}))
            ${loadB(C, contiguous, n).join("\n            ")}
            ${range(R).flatMap((r) => multiplyAdd(r, C, n)).join("\n            ")}
            ${range(R).map((r) => `(local.set $ap${r} (i32.add ${get(`ap${r}`)} ${get("aks")}))`).join("\n            ")}
            (local.set $bp (i32.add ${get("bp")} ${get("bks")}))
            (local.set $k (i32.sub ${get("k")} (i32.const 1)))
            (br $ks)))
          (local.set $bq (i32.add ${get("bias")} (i32.mul ${get("j")} (i32.const ${n.size}))))
          ${stores.join("\n          ")}
          (local.set $j (i32.add ${get("j")} (i32.const ${C})))
          (br $columns)))
        (local.set $i (i32.add ${get("i")} (i32.const ${R})))
        (br $rows)))
      (local.set $p (i32.add ${get("p")} (i32.const 1)))
      (br $products)))
  )`;
}

/**
 * The text of the products' module for a variant:
 * - dtype:      "float32" or "float64", of every operand and the result
 * - contiguous: true if b's columns are next to each other (bjs is the element size)
 * - epilogue:   null, "bias" (dense) or "relu" (dense with relu)
 * - shared:     true if the device's memory is shared with worker threads
 */
export function productModuleText({ dtype, contiguous, epilogue, shared }) {
    const n = numbers(dtype);
    return `(module
  (import "env" "memory" (memory 1 65536${shared ? " shared" : ""}))
  ${BLOCKS.map(([R, C]) => blockFunction(R, C, contiguous, n, epilogue)).join("\n  ")})`;
}
