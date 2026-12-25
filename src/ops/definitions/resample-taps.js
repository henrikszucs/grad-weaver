// The taps of resample (resample.js): for each result position along the axis, the input positions
// it sums and their weights. One function builds them for every kernel, the export to PyTorch
// and the GPUs' tables, on the host, in doubles, so that every backend multiplies by the same
// numbers. The geometry is TensorFlow 2's resize (tf.image.resize, which Keras's Resizing
// computes): half-pixel centres; nearest as PyTorch's "nearest-exact"; Keys's cubic with a = -0.5;
// Lanczos over 3 or 5 lobes; area as a box over the pixels each result pixel covers; and, with
// `antialias`, every filter but nearest and area widened by the scale when shrinking. At the
// borders, taps outside the input are left out and the others scaled to sum to 1, as in
// TensorFlow (linear gives what clamping the index gives; cubic does not).

import { castValues } from "../../core/dtype/index.js";
import { normalizeAxis } from "../../core/graph/shape.js";

// Keras's and TensorFlow's 2-D names for two of the methods.
const ALIASES = { "bilinear": "linear", "bicubic": "cubic" };

// The weight of a tap at distance x >= 0 from the sample, in input pixels (widened ones, with
// antialiasing), and how far each filter reaches.
const keys = (x) => {
    if (x >= 2) {
        return 0;
    }
    return x >= 1 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : (1.5 * x - 2.5) * x * x + 1;
};
// sinc(x) sinc(x / lobes), 0 at every other whole x exactly, so that a sample on a pixel takes it
// alone.
const lanczos = (lobes) => (x) => {
    if (x === 0) {
        return 1;
    }
    if (x >= lobes || Number.isInteger(x)) {
        return 0;
    }
    return (lobes * Math.sin(Math.PI * x) * Math.sin(Math.PI * x / lobes)) / (Math.PI * Math.PI * x * x);
};
const FILTERS = {
    "linear": { "radius": 1, "weight": (x) => (x < 1 ? 1 - x : 0) },
    "cubic": { "radius": 2, "weight": keys },
    "lanczos3": { "radius": 3, "weight": lanczos(3) },
    "lanczos5": { "radius": 5, "weight": lanczos(5) }
};

/** The methods resample takes. */
export const METHODS = Object.freeze(["nearest", "linear", "cubic", "lanczos3", "lanczos5", "area", ...Object.keys(ALIASES)]);

/** The method a name stands for ("bilinear" is "linear"); throws for one that is not a method. */
export function methodOf(name) {
    if (!METHODS.includes(name)) {
        throw new TypeError(`resample's method is "nearest", "linear" ("bilinear"), "cubic" ("bicubic"), "lanczos3", "lanczos5" or "area", not ${JSON.stringify(name)}.`);
    }
    return ALIASES[name] ?? name;
}

// The taps of result position i of `out` along an input of `size`, in order of their input
// positions: [[index, weight], ...], in doubles, none of weight 0. A distance is a whole number
// divided once (in pixels of the result, centre (2i + 1) * size / (2 * out) - 0.5 in the
// input's), so that a tap on a pixel's centre is exactly there.
function tapsOf(i, size, out, method, antialias) {
    if (method === "nearest") {
        return [[Math.floor(((2 * i + 1) * size) / (2 * out)), 1]];
    }
    if (method === "area") {
        // The pixels that [i * size / out, (i + 1) * size / out) covers, each by its share.
        const taps = [];
        for (let j = Math.floor((i * size) / out); j * out < (i + 1) * size; j++) {
            taps.push([j, (Math.min((j + 1) * out, (i + 1) * size) - Math.max(j * out, i * size)) / size]);
        }
        return taps;
    }
    const { radius, weight } = FILTERS[method];
    // Shrinking with antialiasing measures distances in the result's pixels, which widens the filter.
    const widened = antialias && size > out;
    const unit = widened ? 2 * size : 2 * out;
    const reach = radius * (widened ? size / out : 1);
    const centre = ((2 * i + 1) * size - out) / (2 * out);
    const taps = [];
    let sum = 0;
    for (let j = Math.max(Math.floor(centre - reach), 0); j <= Math.min(Math.ceil(centre + reach), size - 1); j++) {
        const w = weight(Math.abs(2 * out * j - (2 * i + 1) * size + out) / unit);
        if (w !== 0) {
            taps.push([j, w]);
            sum += w;
        }
    }
    return sum === 0 ? [] : taps.map(([j, w]) => [j, w / sum]);
}

// Tables made recently, by their arguments: a step's kernels and its gradient's ask for the same.
const made = new Map();
const KEPT = 64;

/**
 * The taps of resample along an axis of `size` input positions scaled to `out`, its weights rounded
 * to `dtype` (the result's) once: { count, taps, indices, weights }, `count` result positions of
 * `taps` slots each, in order; slot t of position r is indices[r * taps + t] (an input position,
 * -1 after the last) and weights[r * taps + t] (a double holding a value of the dtype). Transposed,
 * the table of the transpose: `count` is `size`, and each input position lists the result
 * positions it feeds with their weights, in order. Frozen; made once for the same arguments.
 */
export function resampleTaps(size, out, method, antialias, dtype, transposed = false) {
    const key = `${size},${out},${method},${antialias},${dtype},${transposed}`;
    const known = made.get(key);
    if (known !== undefined) {
        return known;
    }
    const name = methodOf(method);
    let rows = Array.from({ "length": out }, (_, i) => tapsOf(i, size, out, name, antialias));
    if (name !== "nearest") {
        // Rounded to the dtype once; a weight that rounds to 0 is no tap.
        const rounded = castValues(Float64Array.from(rows.flat(), ([, w]) => w), dtype);
        let k = 0;
        rows = rows.map((taps) => taps.map(([j]) => [j, rounded[k++]]).filter(([, w]) => w !== 0));
    }
    if (transposed) {
        const columns = Array.from({ "length": size }, () => []);
        rows.forEach((taps, i) => taps.forEach(([j, w]) => columns[j].push([i, w])));
        rows = columns;
    }
    // Not Math.max(...): a long axis (audio) has more rows than a call takes arguments.
    const taps = rows.reduce((most, row) => Math.max(most, row.length), 1);
    const indices = new Int32Array(rows.length * taps).fill(-1);
    const weights = new Float64Array(rows.length * taps);
    rows.forEach((row, r) => row.forEach(([j, w], t) => {
        indices[r * taps + t] = j;
        weights[r * taps + t] = w;
    }));
    const table = Object.freeze({ "count": rows.length, taps, indices, weights });
    if (made.size >= KEPT) {
        made.delete(made.keys().next().value);
    }
    made.set(key, table);
    return table;
}

/**
 * The table of a resample node: its taps (resampleTaps()) for the sizes of its input and result
 * along `axis` (normalized), its method, antialiasing and result dtype.
 */
export function tapsOfNode(inputShape, { axis, size, method, antialias, transposed }, dtype) {
    const along = normalizeAxis(axis, inputShape.length);
    const [from, to] = transposed ? [size, inputShape[along]] : [inputShape[along], size];
    return resampleTaps(from, to, method, antialias, dtype, transposed);
}

/**
 * The table of resampleTaps() for a GPU: two float32 values per slot, the input position (-1 after
 * the last) and the weight, position r's `taps` slots from 2 * r * taps on. float32 holds every
 * position a GPU's texture or buffer can, and every weight of a dtype it calculates in.
 */
export function gpuTable({ count, taps, indices, weights }) {
    const table = new Float32Array(2 * count * taps);
    for (let k = 0; k < count * taps; k++) {
        table[2 * k] = indices[k];
        table[2 * k + 1] = weights[k];
    }
    return table;
}
