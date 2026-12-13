// The WebAssembly text of the matrix products (matmul, matmulTransposed, dense): one module per
// variant, with a function per block shape. A block of R rows by C columns of the result is summed
// in locals, two columns to a SIMD value (f64x2), so that each value read feeds several
// multiply-adds. Each element gets its additions as the "js" kernels and the reference give them:
// in doubles, from +0, k ascending, rounded to the dtype once, when it is stored (dense: then the
// bias added and rounded, then relu, as its decomposition stores each step). So the results are
// bit for bit those of the reference. With a product's accumulate "float32", float32 sums are added
// up in float32 instead, four columns to a SIMD value (f32x4), each product and addition rounded
// as the reference rounds them in that case.
//
// A block function computes, for products p < count, rows [rowStart, rowEnd) in steps of R and
// columns [colStart, colEnd) in steps of C (the caller gives ranges of whole blocks):
//     c[p][i][j] = sum over k < inner of a[p][i][k] * b[p][k][j]
// with a[p][i][k] at a + p * aStep + i * ais + k * aks, b[p][k][j] at b + p * bStep + k * bks +
// j * bjs, c[p][i][j] at c + p * cStep + i * cs + j * size: byte addresses and strides, so that an
// operand is read as it is, or transposed where it is.

import { BLOCKS, blockLocals, columnOffsets, loadB, multiplyAdd, numbers, store, zeroSums } from "./block-text.js";
import { countDown, countUp, get, moduleText, range } from "./text.js";

// The block shapes of a module of float32 sums: 16 columns are 4 SIMD values, as 8 are in doubles.
export const SINGLE_BLOCKS = [[4, 16], [4, 8], [4, 2], [4, 1], [1, 16], [1, 8], [1, 2], [1, 1]];
export const SINGLE_COLUMNS = [16, 8, 2, 1];

const PARAMS = ["a", "ais", "aks", "b", "bks", "bjs", "c", "cs", "bias", "inner", "rowStart", "rowEnd", "colStart", "colEnd", "count", "aStep", "bStep", "cStep"];

// The function of blocks of R rows by C columns.
function blockFunction(R, C, contiguous, n, epilogue) {
    const offsets = contiguous ? [] : columnOffsets(C, get("bjs"));
    // Each row's address in the result, then its stores.
    const stores = range(R).flatMap((r) => [
        `(local.set $cp (i32.add ${get("cBase")} (i32.add (i32.mul (i32.add ${get("i")} (i32.const ${r})) ${get("cs")}) (i32.mul ${get("j")} (i32.const ${n.size})))))`,
        ...store(r, C, n, epilogue)
    ]);
    // A block's terms, k ascending: b's C values of row k times each row's a value.
    const terms = countDown("ks", "k", get("inner"), [
        ...loadB(C, contiguous, n),
        ...range(R).flatMap((r) => multiplyAdd(r, C, n)),
        ...range(R).map((r) => `(local.set $ap${r} (i32.add ${get(`ap${r}`)} ${get("aks")}))`),
        `(local.set $bp (i32.add ${get("bp")} ${get("bks")}))`
    ]);
    const columns = countUp("columns", "j", get("colStart"), get("colEnd"), C, [
        ...zeroSums(R, C, n),
        ...range(R).map((r) => `(local.set $ap${r} (i32.add ${get("aBase")} (i32.mul (i32.add ${get("i")} (i32.const ${r})) ${get("ais")})))`),
        `(local.set $bp (i32.add ${get("bBase")} (i32.mul ${get("j")} ${get("bjs")})))`,
        ...terms,
        `(local.set $bq (i32.add ${get("bias")} (i32.mul ${get("j")} (i32.const ${n.size}))))`,
        ...stores
    ]);
    const products = countUp("products", "p", "(i32.const 0)", get("count"), 1, [
        `(local.set $aBase (i32.add ${get("a")} (i32.mul ${get("p")} ${get("aStep")})))`,
        `(local.set $bBase (i32.add ${get("b")} (i32.mul ${get("p")} ${get("bStep")})))`,
        `(local.set $cBase (i32.add ${get("c")} (i32.mul ${get("p")} ${get("cStep")})))`,
        ...countUp("rows", "i", get("rowStart"), get("rowEnd"), R, columns)
    ]);
    return `(func (export "block${R}x${C}") ${PARAMS.map((name) => `(param $${name} i32)`).join(" ")}
    ${blockLocals(R, C, n, ["p", "i", "j", "k", "aBase", "bBase", "cBase"])}
    ${[...offsets, ...products].join("\n    ")}
  )`;
}

/**
 * The text of the products' module for a variant:
 * - dtype:      "float32" or "float64", of every operand and the result
 * - contiguous: true if b's columns are next to each other (bjs is the element size)
 * - epilogue:   null, "bias" (dense) or "relu" (dense with relu)
 * - single:     true for float32 sums (a product's accumulate "float32"; float32 only)
 * - shared:     true if the device's memory is shared with worker threads
 */
export function productModuleText({ dtype, contiguous, epilogue, single = false, shared }) {
    const n = numbers(dtype, single);
    return moduleText((single ? SINGLE_BLOCKS : BLOCKS).map(([R, C]) => blockFunction(R, C, contiguous, n, epilogue)), shared);
}
