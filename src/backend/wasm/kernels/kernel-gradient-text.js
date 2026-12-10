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

import { BLOCKS, blockLocals, loadB, multiplyAdd, numbers, store, zeroSums } from "./block-text.js";
import { countUp, get, moduleText, range } from "./text.js";

const PARAMS = ["x", "g", "out", "batch", "rows", "columns", "xStep", "xRow", "xBatch", "gStep", "gRow", "gBatch", "cStart", "cEnd", "oStart", "oEnd"];

/** The function of blocks of R input channels by C output channels for `n`'s dtype. */
function kernelGradientFunction(R, C, n) {
    const channels = range(R);
    const stores = channels.flatMap((r) => [
        `(local.set $cp (i32.add (i32.add ${get("out")} (i32.mul (i32.add ${get("c")} (i32.const ${r})) ${get("gStep")})) (i32.mul ${get("o")} (i32.const ${n.size}))))`,
        ...store(r, C, n, null)
    ]);
    // A row of positions: the x values of the block's channels are next to each other, at $xi.
    const columns = countUp("columns", "q", "(i32.const 0)", get("columns"), 1, [
        ...loadB(C, true, n),
        ...channels.flatMap((r) => multiplyAdd(r, C, n, get("xi"), r * n.size)),
        `(local.set $xi (i32.add ${get("xi")} ${get("xStep")}))`,
        `(local.set $bp (i32.add ${get("bp")} ${get("gStep")}))`
    ]);
    const rows = countUp("rows", "r", "(i32.const 0)", get("rows"), 1, [
        `(local.set $xi ${get("xb")})`,
        `(local.set $bp ${get("gb")})`,
        ...columns,
        `(local.set $xb (i32.add ${get("xb")} ${get("xRow")}))`,
        `(local.set $gb (i32.add ${get("gb")} ${get("gRow")}))`
    ]);
    const images = countUp("images", "bi", "(i32.const 0)", get("batch"), 1, [
        `(local.set $xb (i32.add (i32.add ${get("x")} (i32.mul ${get("bi")} ${get("xBatch")})) (i32.mul ${get("c")} (i32.const ${n.size}))))`,
        `(local.set $gb (i32.add (i32.add ${get("g")} (i32.mul ${get("bi")} ${get("gBatch")})) (i32.mul ${get("o")} (i32.const ${n.size}))))`,
        ...rows
    ]);
    const outputs = countUp("outputs", "o", get("oStart"), get("oEnd"), C, [...zeroSums(R, C), ...images, ...stores]);
    return `(func (export "kgrad${R}x${C}") ${PARAMS.map((name) => `(param $${name} i32)`).join(" ")}
    ${blockLocals(R, C, n, ["c", "o", "bi", "r", "q", "xb", "gb", "xi"])}
    ${countUp("inputs", "c", get("cStart"), get("cEnd"), R, outputs).join("\n    ")}
  )`;
}

/** The text of the kernel gradient's module, with a function per block shape (BLOCKS). */
export function kernelGradientModuleText({ dtype, shared }) {
    const n = numbers(dtype);
    return moduleText(BLOCKS.map(([R, C]) => kernelGradientFunction(R, C, n)), shared);
}
