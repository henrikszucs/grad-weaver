// The WebAssembly text of conv2dKernelGradient: for one tap, blocks of R input channels by C output
// channels of the result (block-text.js), each element summed over the batch and every result
// position whose input is inside the image, in the reference's order (batch, result row, result
// column), in doubles from +0, rounded once when stored: bit for bit the reference's. The caller
// gives the positions as a rectangle per image (the result rows and columns whose input is
// inside), which skips the others as the reference skips them.
//
// A function "kgrad<R>x<C>" computes, for input channels [cStart, cEnd) in steps of R and output
// channels [oStart, oEnd) in steps of C:
//     out[c][o] = sum over b < batch, r < rows, q < columns of x[b][r][q][c] * g[b][r][q][o]
// where x[b][r][q] is at x + b * xBatch + r * xRow + q * xStep and g[b][r][q] at g + b * gBatch +
// r * gRow + q * gStep (byte addresses and strides: the tap's first position, and how its input and
// gradient move), and out[c] at out + c * gStep, out[c][o] at out[c] + o * size.

import { BLOCKS, blockLocals, loadB, multiplyAdd, numbers, range, store, zeroSums } from "./block-text.js";

const PARAMS = ["x", "g", "out", "batch", "rows", "columns", "xStep", "xRow", "xBatch", "gStep", "gRow", "gBatch", "cStart", "cEnd", "oStart", "oEnd"];

const get = (name) => `(local.get $${name})`;

/** The function of blocks of R input channels by C output channels for `n`'s dtype. */
export function kernelGradientFunction(R, C, n) {
    const channels = range(R);
    const stores = channels.flatMap((r) => [
        `(local.set $cp (i32.add (i32.add ${get("out")} (i32.mul (i32.add ${get("c")} (i32.const ${r})) ${get("gStep")})) (i32.mul ${get("o")} (i32.const ${n.size}))))`,
        ...store(r, C, n, null)
    ]);
    // The x values of the block's channels are next to each other, at $xi.
    const multiplyAdds = channels.flatMap((r) => multiplyAdd(r, C, n, get("xi"), r * n.size));
    return `(func (export "kgrad${R}x${C}") ${PARAMS.map((name) => `(param $${name} i32)`).join(" ")}
    ${blockLocals(R, C, n, ["c", "o", "bi", "r", "q", "xb", "gb", "xi"])}
    (local.set $c ${get("cStart")})
    (block $inputsDone (loop $inputs
      (br_if $inputsDone (i32.ge_u ${get("c")} ${get("cEnd")}))
      (local.set $o ${get("oStart")})
      (block $outputsDone (loop $outputs
        (br_if $outputsDone (i32.ge_u ${get("o")} ${get("oEnd")}))
        ${zeroSums(R, C).join("\n        ")}
        (local.set $bi (i32.const 0))
        (block $imagesDone (loop $images
          (br_if $imagesDone (i32.ge_u ${get("bi")} ${get("batch")}))
          (local.set $xb (i32.add (i32.add ${get("x")} (i32.mul ${get("bi")} ${get("xBatch")})) (i32.mul ${get("c")} (i32.const ${n.size}))))
          (local.set $gb (i32.add (i32.add ${get("g")} (i32.mul ${get("bi")} ${get("gBatch")})) (i32.mul ${get("o")} (i32.const ${n.size}))))
          (local.set $r (i32.const 0))
          (block $rowsDone (loop $rows
            (br_if $rowsDone (i32.ge_u ${get("r")} ${get("rows")}))
            (local.set $xi ${get("xb")})
            (local.set $bp ${get("gb")})
            (local.set $q (i32.const 0))
            (block $columnsDone (loop $columns
              (br_if $columnsDone (i32.ge_u ${get("q")} ${get("columns")}))
              ${loadB(C, true, n).join("\n              ")}
              ${multiplyAdds.join("\n              ")}
              (local.set $xi (i32.add ${get("xi")} ${get("xStep")}))
              (local.set $bp (i32.add ${get("bp")} ${get("gStep")}))
              (local.set $q (i32.add ${get("q")} (i32.const 1)))
              (br $columns)))
            (local.set $xb (i32.add ${get("xb")} ${get("xRow")}))
            (local.set $gb (i32.add ${get("gb")} ${get("gRow")}))
            (local.set $r (i32.add ${get("r")} (i32.const 1)))
            (br $rows)))
          (local.set $bi (i32.add ${get("bi")} (i32.const 1)))
          (br $images)))
        ${stores.join("\n        ")}
        (local.set $o (i32.add ${get("o")} (i32.const ${C})))
        (br $outputs)))
      (local.set $c (i32.add ${get("c")} (i32.const ${R})))
      (br $inputs)))
  )`;
}

/** The text of the kernel gradient's module, with a function per block shape (BLOCKS). */
export function kernelGradientModuleText({ dtype, shared }) {
    const n = numbers(dtype);
    return `(module
  (import "env" "memory" (memory 1 65536${shared ? " shared" : ""}))
  ${BLOCKS.map(([R, C]) => kernelGradientFunction(R, C, n)).join("\n  ")})`;
}
