// The register-blocked loop of the "js" matrix products: blocks of 4 rows by 4 columns of the
// result are summed in 16 local variables, so that each value read from an operand feeds four
// multiply-adds (a row kernel read and wrote a sum in memory for every multiply-add). Each element
// still gets its additions in the reference's order and precision, from +0, in doubles, k
// ascending, so the results are bit for bit the reference's. Not for dtypes that wrap at 32 bits,
// whose products need Math.imul.

import { roundingOf } from "./dtypes.js";

// The epilogue of a job of dense or conv2dBias, plain data: its bias's data, the result's dtype,
// and whether relu follows (`activation`).
export const epilogueFor = (bias, output, activation) => ({ "bias": bias.data, "dtype": output.dtype, "relu": activation === "relu" });

// What dense and conv2dBias do after the sum (see put()), from a job's `epilogue`: { bias,
// dtype, relu } (epilogueFor()), with the rounding of the result's dtype; or null.
export function epilogueOf({ epilogue }) {
    if (epilogue === null) {
        return null;
    }
    return { "bias": epilogue.bias, "round": roundingOf(epilogue.dtype), "relu": epilogue.relu };
}

// Stores a result element: the sum as it is, or (dense, conv2dBias) the sum rounded, plus the
// bias of its column, rounded, then relu, as the decomposition stores each step.
export function put(result, index, column, sum, epilogue) {
    if (epilogue === null) {
        result[index] = sum;
        return;
    }
    const value = epilogue.round(epilogue.round(sum) + epilogue.bias[column]);
    result[index] = epilogue.relu && value < 0 ? 0 : value;
}

// Rows [i, i + 4) by columns [j, j + 4).
function block(a, aRow, ais, aks, b, bColumn, bks, bjs, inner, result, index, stride, j, epilogue) {
    const a0 = aRow, a1 = aRow + ais, a2 = aRow + 2 * ais, a3 = aRow + 3 * ais;
    const j1 = bjs, j2 = 2 * bjs, j3 = 3 * bjs;
    let s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
    let s20 = 0, s21 = 0, s22 = 0, s23 = 0, s30 = 0, s31 = 0, s32 = 0, s33 = 0;
    for (let k = 0, ak = 0, bk = bColumn; k < inner; k++, ak += aks, bk += bks) {
        const x0 = a[a0 + ak], x1 = a[a1 + ak], x2 = a[a2 + ak], x3 = a[a3 + ak];
        const y0 = b[bk], y1 = b[bk + j1], y2 = b[bk + j2], y3 = b[bk + j3];
        s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2; s03 += x0 * y3;
        s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2; s13 += x1 * y3;
        s20 += x2 * y0; s21 += x2 * y1; s22 += x2 * y2; s23 += x2 * y3;
        s30 += x3 * y0; s31 += x3 * y1; s32 += x3 * y2; s33 += x3 * y3;
    }
    const i1 = index + stride, i2 = i1 + stride, i3 = i2 + stride;
    put(result, index, j, s00, epilogue); put(result, index + 1, j + 1, s01, epilogue);
    put(result, index + 2, j + 2, s02, epilogue); put(result, index + 3, j + 3, s03, epilogue);
    put(result, i1, j, s10, epilogue); put(result, i1 + 1, j + 1, s11, epilogue);
    put(result, i1 + 2, j + 2, s12, epilogue); put(result, i1 + 3, j + 3, s13, epilogue);
    put(result, i2, j, s20, epilogue); put(result, i2 + 1, j + 1, s21, epilogue);
    put(result, i2 + 2, j + 2, s22, epilogue); put(result, i2 + 3, j + 3, s23, epilogue);
    put(result, i3, j, s30, epilogue); put(result, i3 + 1, j + 1, s31, epilogue);
    put(result, i3 + 2, j + 2, s32, epilogue); put(result, i3 + 3, j + 3, s33, epilogue);
}

/**
 * result[start + i * stride + j] for rows i < rows and columns j < columns: the sum over k of
 * a[aStart + i * ais + k * aks] * b[bStart + k * bks + j * bjs]. The strides read an operand as
 * it is, or transposed where it is; the result's rows are `stride` apart, `columns` by default.
 * `epilogue` is null, or { bias, round, relu } for dense. Only the rows [rowStart, rowEnd) are
 * computed, so that threads can share the rows.
 */
export function multiplyBlocks(a, aStart, ais, aks, b, bStart, bks, bjs, result, start, rows, inner, columns, epilogue = null, rowStart = 0, rowEnd = rows, stride = columns) {
    const rowsEnd = rowEnd - ((rowEnd - rowStart) % 4);
    const columnsEnd = columns - (columns % 4);
    for (let i = rowStart; i < rowsEnd; i += 4) {
        const aRow = aStart + i * ais;
        const index = start + i * stride;
        for (let j = 0; j < columnsEnd; j += 4) {
            block(a, aRow, ais, aks, b, bStart + j * bjs, bks, bjs, inner, result, index + j, stride, j, epilogue);
        }
        // Columns left over: four rows by one column.
        for (let j = columnsEnd; j < columns; j++) {
            const a1 = aRow + ais, a2 = a1 + ais, a3 = a2 + ais;
            let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (let k = 0, ak = 0, bk = bStart + j * bjs; k < inner; k++, ak += aks, bk += bks) {
                const y = b[bk];
                s0 += a[aRow + ak] * y; s1 += a[a1 + ak] * y; s2 += a[a2 + ak] * y; s3 += a[a3 + ak] * y;
            }
            put(result, index + j, j, s0, epilogue);
            put(result, index + stride + j, j, s1, epilogue);
            put(result, index + 2 * stride + j, j, s2, epilogue);
            put(result, index + 3 * stride + j, j, s3, epilogue);
        }
    }
    // Rows left over: one row by four columns, then one element at a time.
    for (let i = rowsEnd; i < rowEnd; i++) {
        const aRow = aStart + i * ais;
        const index = start + i * stride;
        for (let j = 0; j < columnsEnd; j += 4) {
            let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (let k = 0, ak = aRow, bk = bStart + j * bjs; k < inner; k++, ak += aks, bk += bks) {
                const x = a[ak];
                s0 += x * b[bk]; s1 += x * b[bk + bjs]; s2 += x * b[bk + 2 * bjs]; s3 += x * b[bk + 3 * bjs];
            }
            put(result, index + j, j, s0, epilogue);
            put(result, index + j + 1, j + 1, s1, epilogue);
            put(result, index + j + 2, j + 2, s2, epilogue);
            put(result, index + j + 3, j + 3, s3, epilogue);
        }
        for (let j = columnsEnd; j < columns; j++) {
            let s = 0;
            for (let k = 0, ak = aRow, bk = bStart + j * bjs; k < inner; k++, ak += aks, bk += bks) {
                s += a[ak] * b[bk];
            }
            put(result, index + j, j, s, epilogue);
        }
    }
    return result;
}

/**
 * multiplyBlocks() with sums in float32 (a product's `accumulate` "float32"): every product and
 * every addition rounded, from +0, k ascending, as the reference adds them. One element at a time:
 * "js" is the reference here, not the fast backend.
 */
export function multiplySingle(a, aStart, ais, aks, b, bStart, bks, bjs, result, start, rows, inner, columns, epilogue = null, rowStart = 0, rowEnd = rows, stride = columns) {
    const round = Math.fround;
    for (let i = rowStart; i < rowEnd; i++) {
        const aRow = aStart + i * ais;
        const index = start + i * stride;
        for (let j = 0; j < columns; j++) {
            let s = 0;
            for (let k = 0, ak = aRow, bk = bStart + j * bjs; k < inner; k++, ak += aks, bk += bks) {
                s = round(s + round(a[ak] * b[bk]));
            }
            put(result, index + j, j, s, epilogue);
        }
    }
    return result;
}

