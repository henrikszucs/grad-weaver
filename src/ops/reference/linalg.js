// Reference kernel of the matrix product (ops/definitions/linalg.js).

import { allocate, defineReferenceKernel } from "./registry.js";
import { wrapsAt32Bits } from "./util.js";

defineReferenceKernel("matmul", ([a, b], attrs, output) => {
    const [rows, inner] = a.shape;
    const columns = b.shape[1];
    const result = allocate(output);
    const wrapped = wrapsAt32Bits(output.dtype);
    for (let i = 0; i < rows; i++) {
        for (let j = 0; j < columns; j++) {
            // Summed in double precision, then rounded once when stored.
            let sum = 0;
            for (let k = 0; k < inner; k++) {
                if (wrapped) {
                    sum = (sum + Math.imul(a.data[i * inner + k], b.data[k * columns + j])) | 0;
                } else {
                    sum += a.data[i * inner + k] * b.data[k * columns + j];
                }
            }
            result[i * columns + j] = sum;
        }
    }
    return result;
});
