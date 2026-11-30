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

import { BLOCKS, blockLocals, columnOffsets, loadB, multiplyAdd, numbers, range, store, zeroSums } from "./block-text.js";

export { BLOCKS };

const PARAMS = ["a", "ais", "aks", "b", "bks", "bjs", "c", "cs", "bias", "inner", "rowStart", "rowEnd", "colStart", "colEnd", "count", "aStep", "bStep", "cStep"];

// The function of blocks of R rows by C columns.
function blockFunction(R, C, contiguous, n, epilogue) {
    const offsets = contiguous ? [] : columnOffsets(C, "(local.get $bjs)");
    const get = (name) => `(local.get $${name})`;
    // Each row's address in the result, then its stores.
    const stores = range(R).flatMap((r) => [
        `(local.set $cp (i32.add ${get("cBase")} (i32.add (i32.mul (i32.add ${get("i")} (i32.const ${r})) ${get("cs")}) (i32.mul ${get("j")} (i32.const ${n.size})))))`,
        ...store(r, C, n, epilogue)
    ]);
    return `(func (export "block${R}x${C}") ${PARAMS.map((name) => `(param $${name} i32)`).join(" ")}
    ${blockLocals(R, C, n, ["p", "i", "j", "k", "aBase", "bBase", "cBase"])}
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
          ${zeroSums(R, C).join("\n          ")}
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
