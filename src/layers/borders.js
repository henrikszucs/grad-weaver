// The layers that cut or add rows at the edges of sequences, images and volumes, channels last, as
// Keras's: Cropping1D, 2D and 3D (slices) and ZeroPadding1D, 2D and 3D (pad with zeros).

import { formatShape } from "../core/graph/shape.js";
import { requireSpatial } from "./spatial.js";
import { Layer } from "./layer.js";

const AXES = { 1: "[before, after]", 2: "[height, width] or [[top, bottom], [left, right]]", 3: "[depth, height, width] or a pair [before, after] for each" };

/**
 * The rows before and after each of `rank` spatial axes: [[before, after], ...]. Given as one
 * number for every side; as one per axis, for both its sides (but for one axis, where two numbers
 * are [before, after], as in Keras); or as a pair [before, after] per axis.
 */
function bordersOf(value, name, layer, rank) {
    const count = (n) => Number.isInteger(n) && n >= 0;
    let pairs = null;
    if (count(value)) {
        pairs = new Array(rank).fill([value, value]);
    } else if (Array.isArray(value) && rank === 1 && value.length === 2 && value.every(count)) {
        pairs = [value];
    } else if (Array.isArray(value) && value.length === rank) {
        pairs = value.map((item) => (count(item) ? [item, item] : item));
    }
    if (pairs === null || !pairs.every((pair) => Array.isArray(pair) && pair.length === 2 && pair.every(count))) {
        throw new TypeError(`Layer "${layer}": "${name}" must be a whole number of at least 0, or ${AXES[rank]}.`);
    }
    return pairs.map(([before, after]) => [before, after]);
}

// What the layers of a kind share: their option (`static option`), its default, and the rank.
class Borders extends Layer {
    static inputCount = 1;
    static rank = 2;

    constructor(options = {}) {
        super(options);
        const { rank, option, fallback } = this.constructor;
        this[option] = bordersOf(options[option] ?? fallback, option, this.name, rank);
    }
}

class Cropping extends Borders {
    static option = "cropping";
    static options = ["cropping"];

    call([x], ops) {
        const { rank } = this.constructor;
        requireSpatial(this, x.shape.slice(1), rank);
        return this.cropping.reduce((result, [before, after], k) => {
            const size = x.shape[k + 1];
            if (size - before - after < 1) {
                throw new RangeError(`Layer "${this.name}" cuts ${before + after} rows from axis ${k + 1} of ${formatShape(x.shape.slice(1))}, which leaves none.`);
            }
            return before + after === 0 ? result : ops.slice(result, k + 1, before, size - before - after);
        }, x);
    }
}

class ZeroPadding extends Borders {
    static option = "padding";
    static options = ["padding"];
    static fallback = 1;

    call([x], ops) {
        const { rank } = this.constructor;
        requireSpatial(this, x.shape.slice(1), rank);
        return ops.pad(x, [0, 0, ...this.padding.flat(), 0, 0]);
    }
}

/**
 * Cuts rows from the start and the end of each sequence: `cropping`, [before, after] or one
 * number for both. Default 1.
 */
export class Cropping1D extends Cropping {
    static typeName = "cropping1d";
    static className = "Cropping1D";
    static options = [];
    static rank = 1;
    static fallback = 1;
}

/**
 * Cuts rows and columns from the edges of each image: `cropping`, [[top, bottom], [left, right]],
 * [height, width] (from both sides) or one number. Default 0.
 */
export class Cropping2D extends Cropping {
    static typeName = "cropping2d";
    static className = "Cropping2D";
    static options = [];
    static rank = 2;
    static fallback = 0;
}

/** Cuts from the edges of each volume, along depth, height and width: `cropping` as Cropping2D's. Default 1. */
export class Cropping3D extends Cropping {
    static typeName = "cropping3d";
    static className = "Cropping3D";
    static options = [];
    static rank = 3;
    static fallback = 1;
}

/** Adds zeros at the start and the end of each sequence: `padding`, [before, after] or one number. Default 1. */
export class ZeroPadding1D extends ZeroPadding {
    static typeName = "zeroPadding1d";
    static className = "ZeroPadding1D";
    static options = [];
    static rank = 1;
}

/** Adds rows and columns of zeros around each image: `padding` as Cropping2D's `cropping`. Default 1. */
export class ZeroPadding2D extends ZeroPadding {
    static typeName = "zeroPadding2d";
    static className = "ZeroPadding2D";
    static options = [];
    static rank = 2;
}

/** Adds zeros around each volume: `padding` as Cropping3D's `cropping`. Default 1. */
export class ZeroPadding3D extends ZeroPadding {
    static typeName = "zeroPadding3d";
    static className = "ZeroPadding3D";
    static options = [];
    static rank = 3;
}
