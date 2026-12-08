// Initializers of matrices: Orthogonal (rows or columns orthonormal) and Identity (ones on the
// diagonal), each times a gain. Both take a kernel of matrices, of at least two dimensions;
// Identity, as Keras's, exactly two.

import { sizeOf } from "../core/graph/shape.js";
import { finiteOption, Initializer } from "./initializer.js";

// Orthonormal columns from the columns of `values` ([rows, columns], row by row, rows >= columns),
// in place: Gram-Schmidt, each column made orthogonal to those before it twice, which keeps them
// orthogonal to the last bits ("twice is enough"). That is the Q of the QR factorization whose R
// has a positive diagonal.
function orthonormalColumns(values, rows, columns) {
    const at = (row, column) => row * columns + column;
    for (let column = 0; column < columns; column++) {
        for (let pass = 0; pass < 2; pass++) {
            for (let before = 0; before < column; before++) {
                let dot = 0;
                for (let row = 0; row < rows; row++) {
                    dot += values[at(row, before)] * values[at(row, column)];
                }
                for (let row = 0; row < rows; row++) {
                    values[at(row, column)] -= dot * values[at(row, before)];
                }
            }
        }
        let squares = 0;
        for (let row = 0; row < rows; row++) {
            squares += values[at(row, column)] ** 2;
        }
        const length = Math.sqrt(squares);
        for (let row = 0; row < rows; row++) {
            values[at(row, column)] /= length;
        }
    }
    return values;
}

/**
 * A matrix whose rows or columns are orthonormal, times `gain` (Saxe et al. 2014): what the
 * recurrent kernels of recurrent layers start with, as in Keras, so that a state keeps its size
 * from step to step. Every dimension but the last counts as rows, the last as columns. As Keras
 * computes it: the Q of the QR factorization of normally distributed numbers, with R's diagonal
 * positive, transposed where there are fewer rows than columns (so the rows are orthonormal).
 */
export class Orthogonal extends Initializer {
    static className = "Orthogonal";
    static options = ["gain"];

    /**
     * @param options the initializer options, and
     * - gain: what the matrix is multiplied by. Default 1.
     */
    constructor(options = {}) {
        super(options);
        this.gain = finiteOption(options, "gain", 1, "Orthogonal");
    }

    initialize(shape, random) {
        if (shape.length < 2) {
            throw new RangeError(`Orthogonal starts matrices, of at least two dimensions, but got a shape [${shape.join(", ")}].`);
        }
        const rows = sizeOf(shape.slice(0, -1));
        const columns = shape.at(-1);
        const [tall, narrow] = [Math.max(rows, columns), Math.min(rows, columns)];
        const normals = new Float64Array(tall * narrow);
        for (let i = 0; i < normals.length; i++) {
            normals[i] = random.normal();
        }
        const q = orthonormalColumns(normals, tall, narrow);
        const values = new Float64Array(rows * columns);
        for (let row = 0; row < rows; row++) {
            for (let column = 0; column < columns; column++) {
                // Q is [rows, columns] if there are as many rows or more; its transpose otherwise.
                values[row * columns + column] = (rows >= columns ? q[row * narrow + column] : q[column * narrow + row]) * this.gain;
            }
        }
        return values;
    }
}

/**
 * The identity matrix times `gain` (Keras's Identity): ones on the diagonal, also of a matrix
 * that is not square, zeros elsewhere. Takes shapes of exactly two dimensions.
 */
export class Identity extends Initializer {
    static className = "Identity";
    static options = ["gain"];

    /**
     * @param options the initializer options, and
     * - gain: the diagonal's value. Default 1.
     */
    constructor(options = {}) {
        super(options);
        this.gain = finiteOption(options, "gain", 1, "Identity");
    }

    initialize(shape) {
        if (shape.length !== 2) {
            throw new RangeError(`Identity starts matrices, of two dimensions, but got a shape [${shape.join(", ")}].`);
        }
        const [rows, columns] = shape;
        const values = new Float64Array(rows * columns);
        for (let i = 0; i < Math.min(rows, columns); i++) {
            values[i * columns + i] = this.gain;
        }
        return values;
    }
}
