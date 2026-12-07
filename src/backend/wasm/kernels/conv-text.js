// The WebAssembly text of conv2d, conv2dBias and conv2dTranspose: blocks of R neighbouring pixels
// of a result row by C channels (block-text.js). Each result element gets its terms as the "js"
// kernels and the reference add them: tap by tap (kernel row, then column), skipping a tap whose
// input is outside the image (never adding it as a zero: zero times an infinity is NaN), and
// within a tap the input channels ascending; in doubles from +0, rounded once when stored. So the
// results are bit for bit the reference's. Where all R pixels see a tap, they share each weight
// read; where only some do (at a border, or with strides), each of those sums the tap on its own.
//
// A function "conv<R>x<C>" computes the result rows [rowStart, rowEnd) (a row being b * OH + oh),
// pixels [owStart, owEnd) of each in steps of R, channels [oStart, oEnd) in steps of C, of
//     out[b][oh][ow][o] = sum over taps (i, j) whose input (ih, iw) is inside x, and n < Cin, of
//                         x[b][ih][iw][n] * w[i][j][n][o]
// with x [B, H, W, Cin], w [kh, kw, Cin, Cout] and out [B, OH, OW, Cout] at byte addresses. For
// conv2d, (ih, iw) = (oh * down + i * dh - top, ow * across + j * dw - left), dh and dw being the
// dilations. For conv2dTranspose, w is its kernel with each tap's two channel axes swapped (the
// caller copies it so), and (ih, iw) = ((oh + top - i * dh) / down, (ow + left - j * dw) / across),
// where both divide exactly.

import { BLOCKS, blockLocals, loadB, multiplyAdd, numbers, range, store, zeroSums } from "./block-text.js";

const PARAMS = ["x", "H", "W", "Cin", "w", "out", "OH", "OW", "Cout", "kh", "kw", "top", "left", "down", "across", "dh", "dw", "rowStart", "rowEnd", "owStart", "owEnd", "oStart", "oEnd", "bias"];

const get = (name) => `(local.get $${name})`;
const and = (...conditions) => conditions.reduce((all, condition) => `(i32.and ${all} ${condition})`);

// The input row of tap row i, into $ih, and whether it is inside x, into $vh.
function inputRow(transpose) {
    if (!transpose) {
        return [
            `(local.set $ih (i32.sub (i32.add (i32.mul ${get("oh")} ${get("down")}) (i32.mul ${get("i")} ${get("dh")})) ${get("top")}))`,
            `(local.set $vh ${and(`(i32.ge_s ${get("ih")} (i32.const 0))`, `(i32.lt_s ${get("ih")} ${get("H")})`)})`
        ];
    }
    return [
        `(local.set $sh (i32.sub (i32.add ${get("oh")} ${get("top")}) (i32.mul ${get("i")} ${get("dh")})))`,
        `(local.set $ih (i32.div_s ${get("sh")} ${get("down")}))`,
        `(local.set $vh ${and(`(i32.ge_s ${get("sh")} (i32.const 0))`, `(i32.eqz (i32.rem_s ${get("sh")} ${get("down")}))`, `(i32.lt_s ${get("ih")} ${get("H")})`)})`
    ];
}

// Pixel p's input column for tap column j, whether it is inside x ($v<p>), and the address of its
// first input channel ($ap<p>), from the input row's address $xRow.
function inputColumn(p, transpose, size) {
    const lines = transpose
        ? [
            `(local.set $sw (i32.sub (i32.add (i32.add ${get("ow")} (i32.const ${p})) ${get("left")}) (i32.mul ${get("j")} ${get("dw")})))`,
            `(local.set $iw (i32.div_s ${get("sw")} ${get("across")}))`,
            `(local.set $v${p} ${and(`(i32.ge_s ${get("sw")} (i32.const 0))`, `(i32.eqz (i32.rem_s ${get("sw")} ${get("across")}))`, `(i32.lt_s ${get("iw")} ${get("W")})`)})`
        ]
        : [
            `(local.set $iw (i32.sub (i32.add (i32.mul (i32.add ${get("ow")} (i32.const ${p})) ${get("across")}) (i32.mul ${get("j")} ${get("dw")})) ${get("left")}))`,
            `(local.set $v${p} ${and(`(i32.ge_s ${get("iw")} (i32.const 0))`, `(i32.lt_s ${get("iw")} ${get("W")})`)})`
        ];
    lines.push(`(local.set $ap${p} (i32.add ${get("xRow")} (i32.mul (i32.mul ${get("iw")} ${get("Cin")}) (i32.const ${size}))))`);
    return lines;
}

// The terms of one tap for the rows `rows` of the block: the input channels n < Cin, each weight
// row Cout values after the last.
function tapTerms(rows, C, n) {
    return `(local.set $k ${get("Cin")})
                (block $termsDone (loop $terms
                  (br_if $termsDone (i32.eqz ${get("k")}))
                  ${loadB(C, true, n).join("\n                  ")}
                  ${rows.flatMap((r) => multiplyAdd(r, C, n)).join("\n                  ")}
                  ${rows.map((r) => `(local.set $ap${r} (i32.add ${get(`ap${r}`)} (i32.const ${n.size})))`).join("\n                  ")}
                  (local.set $bp (i32.add ${get("bp")} ${get("rowBytes")}))
                  (local.set $k (i32.sub ${get("k")} (i32.const 1)))
                  (br $terms)))`;
}

/**
 * The function of blocks of R pixels by C channels for `n`'s dtype (block-text.js numbers()),
 * with the epilogue null, "bias" or "relu" (conv2dBias), of conv2d or (`transpose`) of
 * conv2dTranspose.
 */
export function convFunction(R, C, n, epilogue, transpose) {
    const pixels = range(R);
    // Where all R pixels see the tap, they share its weights; otherwise each that does sums it alone.
    const partial = R === 1 ? "" : `(else
                ${pixels.map((p) => `(if ${get(`v${p}`)} (then (local.set $bp ${get("bStart")}) ${tapTerms([p], C, n)}))`).join("\n                ")})`;
    const stores = pixels.flatMap((p) => [
        `(local.set $cp (i32.add ${get("out")} (i32.mul (i32.add (i32.mul (i32.add (i32.mul ${get("row")} ${get("OW")}) (i32.add ${get("ow")} (i32.const ${p}))) ${get("Cout")}) ${get("o")}) (i32.const ${n.size}))))`,
        ...store(p, C, n, epilogue)
    ]);
    const addresses = ["row", "b", "oh", "ow", "o", "i", "j", "k", "ih", "iw", "sh", "sw", "vh", "xRow", "bStart", "rowBytes", ...pixels.map((p) => `v${p}`)];
    return `(func (export "conv${R}x${C}") ${PARAMS.map((name) => `(param $${name} i32)`).join(" ")}
    ${blockLocals(R, C, n, addresses)}
    (local.set $rowBytes (i32.mul ${get("Cout")} (i32.const ${n.size})))
    (local.set $row ${get("rowStart")})
    (block $rowsDone (loop $rows
      (br_if $rowsDone (i32.ge_u ${get("row")} ${get("rowEnd")}))
      (local.set $b (i32.div_u ${get("row")} ${get("OH")}))
      (local.set $oh (i32.rem_u ${get("row")} ${get("OH")}))
      (local.set $ow ${get("owStart")})
      (block $pixelsDone (loop $pixels
        (br_if $pixelsDone (i32.ge_u ${get("ow")} ${get("owEnd")}))
        (local.set $o ${get("oStart")})
        (block $channelsDone (loop $channels
          (br_if $channelsDone (i32.ge_u ${get("o")} ${get("oEnd")}))
          ${zeroSums(R, C).join("\n          ")}
          (local.set $i (i32.const 0))
          (block $tapRowsDone (loop $tapRows
            (br_if $tapRowsDone (i32.ge_u ${get("i")} ${get("kh")}))
            ${inputRow(transpose).join("\n            ")}
            (if ${get("vh")} (then
              (local.set $xRow (i32.add ${get("x")} (i32.mul (i32.mul (i32.mul (i32.add (i32.mul ${get("b")} ${get("H")}) ${get("ih")}) ${get("W")}) ${get("Cin")}) (i32.const ${n.size}))))
              (local.set $j (i32.const 0))
              (block $tapColumnsDone (loop $tapColumns
                (br_if $tapColumnsDone (i32.ge_u ${get("j")} ${get("kw")}))
                ${pixels.flatMap((p) => inputColumn(p, transpose, n.size)).join("\n                ")}
                (local.set $bStart (i32.add ${get("w")} (i32.mul (i32.add (i32.mul (i32.mul (i32.add (i32.mul ${get("i")} ${get("kw")}) ${get("j")}) ${get("Cin")}) ${get("Cout")}) ${get("o")}) (i32.const ${n.size}))))
                (if ${and(...pixels.map((p) => get(`v${p}`)))} (then
                  (local.set $bp ${get("bStart")})
                  ${tapTerms(pixels, C, n)})
                ${partial})
                (local.set $j (i32.add ${get("j")} (i32.const 1)))
                (br $tapColumns)))))
            (local.set $i (i32.add ${get("i")} (i32.const 1)))
            (br $tapRows)))
          (local.set $bq (i32.add ${get("bias")} (i32.mul ${get("o")} (i32.const ${n.size}))))
          ${stores.join("\n          ")}
          (local.set $o (i32.add ${get("o")} (i32.const ${C})))
          (br $channels)))
        (local.set $ow (i32.add ${get("ow")} (i32.const ${R})))
        (br $pixels)))
      (local.set $row (i32.add ${get("row")} (i32.const 1)))
      (br $rows)))
  )`;
}

/**
 * The text of a convolutions' module, with a function per block shape (BLOCKS): dtype "float32" or
 * "float64", epilogue null, "bias" or "relu", `transpose` for conv2dTranspose, `shared` memory.
 */
export function convModuleText({ dtype, epilogue, transpose, shared }) {
    const n = numbers(dtype);
    return `(module
  (import "env" "memory" (memory 1 65536${shared ? " shared" : ""}))
  ${BLOCKS.map(([R, C]) => convFunction(R, C, n, epilogue, transpose)).join("\n  ")})`;
}
