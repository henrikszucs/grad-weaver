// Reference kernel of the matrix product (ops/definitions/linalg.js).

import { productLayout } from "../definitions/linalg.js";
import { allocate, defineReferenceKernel } from "./registry.js";
import { wrapsAt32Bits } from "./util.js";

defineReferenceKernel("matmul", ([a, b], attrs, output) => {
    const { count, rows, inner, columns, batched } = productLayout(a.shape, b.shape);
    const result = allocate(output);
    const wrapped = wrapsAt32Bits(output.dtype);
    for (let p = 0; p < count; p++) {
        const left = p * rows * inner;
        const right = batched ? p * inner * columns : 0;
        const out = p * rows * columns;
        for (let i = 0; i < rows; i++) {
            for (let j = 0; j < columns; j++) {
                // Summed in double precision, then rounded once when stored.
                let sum = 0;
                for (let k = 0; k < inner; k++) {
                    if (wrapped) {
                        sum = (sum + Math.imul(a.data[left + i * inner + k], b.data[right + k * columns + j])) | 0;
                    } else {
                        sum += a.data[left + i * inner + k] * b.data[right + k * columns + j];
                    }
                }
                result[out + i * columns + j] = sum;
            }
        }
    }
    return result;
});
