// Resizing in fromPixels() (`size`, `fit` and `interpolation`; the plans:
// docs/plans/done/2026-12-03-resizing-pixels.md, -nearest-pixels.md and -area-pixels.md): where each
// pixel of the tensor samples the image, for the host (pixels.js) and the GPUs' shaders, which take
// these numbers as literals. Half-pixel centres: target pixel (x, y) samples the source at
// (x * sx + bx, y * sy + by), in source pixels whose centres are whole numbers. Bilinear weighs the
// four nearest by distance, the edges clamped; nearest takes the pixel under the centre, its index
// worked out in whole numbers (nearestIndex()), so that a GPU's float32 and the host's float64
// cannot round a centre on an edge to different sides; area takes the mean of the pixels that the
// target pixel's square, [x * sx + x0, (x + 1) * sx + x0), covers, weighted by how much of each.
// "contain" leaves 0 where a target pixel's centre is outside the image, which is decided in whole
// numbers too, for every interpolation (insideRange()): the columns and rows inside are a range,
// which the host and the shaders compare a pixel's index with.

const FITS = ["fill", "cover", "contain"];
const INTERPOLATIONS = ["bilinear", "nearest", "area"];

/**
 * How an image of `width` by `height` becomes one of `size` ([height, width]) as `fit` and
 * `interpolation` ask: { width, height, sx, sy, bx, by, x0, y0, padded, interpolation, scales,
 * inside }, the tensor's size, the source pixels per target pixel, the offsets of the sampling and
 * the corner of the region the target covers, whether target pixels outside the image are 0
 * ("contain"), the interpolation, each axis's scale as whole numbers [A, B] (s = A / B, in lowest
 * terms) for nearestIndex(), and the columns and the rows whose centres are inside the image
 * ([[first, last], [first, last]], insideRange()). Without `size`, the image's own size and pixels.
 */
export function resizing(width, height, size, fit = "fill", interpolation = "bilinear") {
    if (!FITS.includes(fit)) {
        throw new TypeError(`"fit" is "fill", "cover" or "contain", not ${JSON.stringify(fit)}.`);
    }
    if (!INTERPOLATIONS.includes(interpolation)) {
        throw new TypeError(`"interpolation" is "bilinear", "nearest" or "area", not ${JSON.stringify(interpolation)}.`);
    }
    if (size === undefined) {
        return { width, height, "sx": 1, "sy": 1, "bx": 0, "by": 0, "x0": 0, "y0": 0, "padded": false, interpolation, "scales": [[1, 1], [1, 1]], "inside": [[0, width - 1], [0, height - 1]] };
    }
    if (!Array.isArray(size) || size.length !== 2 || !size.every((side) => Number.isInteger(side) && side > 0)) {
        throw new TypeError(`"size" is [height, width], two whole numbers of 1 or more, not ${JSON.stringify(size)}.`);
    }
    const [targetHeight, targetWidth] = size;
    let ratios = [[width, targetWidth], [height, targetHeight]];
    if (fit !== "fill") {
        // "cover" scales by the smaller ratio, "contain" by the larger, on both axes.
        const widthSmaller = width * targetHeight <= height * targetWidth;
        const ratio = (fit === "cover") === widthSmaller ? [width, targetWidth] : [height, targetHeight];
        ratios = [ratio, ratio];
    }
    const [sx, sy] = ratios.map(([a, b]) => a / b);
    // In lowest terms, which keeps the whole numbers of nearestIndex() small (3000 pixels made
    // 2000 are 3 to 2).
    const scales = ratios.map(([a, b]) => [a / gcd(a, b), b / gcd(a, b)]);
    // The corner of the source region the target covers: inside the image for "cover", outside
    // it (a margin) for "contain".
    const [x0, y0] = [(width - targetWidth * sx) / 2, (height - targetHeight * sy) / 2];
    return {
        "width": targetWidth, "height": targetHeight, sx, sy, "bx": x0 + sx / 2 - 0.5, "by": y0 + sy / 2 - 0.5, x0, y0,
        "padded": fit === "contain", interpolation, scales,
        "inside": [insideRange(targetWidth, width, scales[0]), insideRange(targetHeight, height, scales[1])]
    };
}

// The greatest common divisor of two whole numbers of 1 or more.
function gcd(a, b) {
    return b === 0 ? a : gcd(b, a % b);
}

/**
 * The target pixels along an axis whose centres are inside the image, [first, last] (first > last
 * where none is): of `target` pixels, `source` in the image, with the scale [A, B]. Pixel t's
 * centre is at x0 + (t + 0.5) * A / B, which is in [0, source) where 0 <= (2t + 1 - target) * A +
 * source * B < 2 * B * source: whole numbers, so that the host and a GPU's float32 decide alike
 * for a centre on the image's edge (the later side, as nearestIndex() does).
 */
export function insideRange(target, source, [a, b]) {
    // t >= ((target - 1) * A - source * B) / (2A), and t < ((target - 1) * A + source * B) / (2A).
    const first = Math.ceil(((target - 1) * a - source * b) / (2 * a));
    const end = Math.ceil(((target - 1) * a + source * b) / (2 * a));
    return [Math.max(first, 0), Math.min(end, target) - 1];
}

// True where target pixel (x, y) is outside the image of a resize (resizing()): 0 for "contain".
export function outsideImage({ padded, inside }, x, y) {
    return padded && (x < inside[0][0] || x > inside[0][1] || y < inside[1][0] || y > inside[1][1]);
}

/**
 * The index of the source pixel under the centre of target pixel `t` along an axis of `target`
 * pixels, `source` in the image, with the scale [A, B] (resizing()): floor(x0 + (t + 0.5) * A / B)
 * as whole numbers, floor(((2t + 1 - target) * A + source * B) / (2B)); outside [0, source) for a
 * centre outside the image ("contain").
 */
export function nearestIndex(t, target, source, [a, b]) {
    return Math.floor(((2 * t + 1 - target) * a + source * b) / (2 * b));
}

/**
 * The values of an image's pixels resized (resizing()): `read(x, y, channel)` reads a source
 * pixel's channel; resolves `channels` values of each target pixel into `values` from `start`
 * on. `round` for an integer dtype: the nearest integer, half up.
 */
export function sampleImage(read, sourceWidth, sourceHeight, resize, channels, values, start, round) {
    const { width, height, sx, sy, bx, by } = resize;
    const clampX = (x) => Math.min(Math.max(x, 0), sourceWidth - 1);
    const clampY = (y) => Math.min(Math.max(y, 0), sourceHeight - 1);
    if (resize.interpolation === "nearest") {
        sampleNearest(read, sourceWidth, sourceHeight, resize, channels, values, start, round);
        return;
    }
    if (resize.interpolation === "area") {
        sampleArea(read, sourceWidth, sourceHeight, resize, channels, values, start, round);
        return;
    }
    for (let y = 0; y < height; y++) {
        const py = y * sy + by;
        const ya = Math.floor(py);
        const fy = py - ya;
        for (let x = 0; x < width; x++) {
            const px = x * sx + bx;
            const xa = Math.floor(px);
            const fx = px - xa;
            const at = start + (y * width + x) * channels;
            if (outsideImage(resize, x, y)) {
                values.fill(0, at, at + channels);
                continue;
            }
            const [x1, x2, y1, y2] = [clampX(xa), clampX(xa + 1), clampY(ya), clampY(ya + 1)];
            for (let c = 0; c < channels; c++) {
                const top = lerp(read(x1, y1, c), read(x2, y1, c), fx);
                const value = lerp(top, lerp(read(x1, y2, c), read(x2, y2, c), fx), fy);
                values[at + c] = round ? Math.floor(value + 0.5) : value;
            }
        }
    }
}

// sampleImage() with nearest: each target pixel the source pixel under its centre.
function sampleNearest(read, sourceWidth, sourceHeight, resize, channels, values, start, round) {
    const { width, height, scales } = resize;
    for (let y = 0; y < height; y++) {
        const sourceY = nearestIndex(y, height, sourceHeight, scales[1]);
        for (let x = 0; x < width; x++) {
            const sourceX = nearestIndex(x, width, sourceWidth, scales[0]);
            const at = start + (y * width + x) * channels;
            const outside = outsideImage(resize, x, y);
            for (let c = 0; c < channels; c++) {
                const value = outside ? 0 : read(Math.min(Math.max(sourceX, 0), sourceWidth - 1), Math.min(Math.max(sourceY, 0), sourceHeight - 1), c);
                values[at + c] = round ? Math.floor(value + 0.5) : value;
            }
        }
    }
}

// sampleImage() with area: each target pixel the mean of the source pixels its square covers,
// clipped to the image, each weighted by the part covered, added in the order the shaders add.
function sampleArea(read, sourceWidth, sourceHeight, resize, channels, values, start, round) {
    const { width, height, sx, sy, x0, y0 } = resize;
    for (let y = 0; y < height; y++) {
        const top = y * sy + y0;
        const [low, high] = [Math.max(top, 0), Math.min(top + sy, sourceHeight)];
        for (let x = 0; x < width; x++) {
            const left = x * sx + x0;
            const [first, last] = [Math.max(left, 0), Math.min(left + sx, sourceWidth)];
            const at = start + (y * width + x) * channels;
            if (outsideImage(resize, x, y)) {
                values.fill(0, at, at + channels);
                continue;
            }
            for (let c = 0; c < channels; c++) {
                let [sum, area] = [0, 0];
                for (let row = Math.floor(low); row < high; row++) {
                    const tall = Math.min(high, row + 1) - Math.max(low, row);
                    for (let column = Math.floor(first); column < last; column++) {
                        const weight = (Math.min(last, column + 1) - Math.max(first, column)) * tall;
                        sum += read(column, row, c) * weight;
                        area += weight;
                    }
                }
                values[at + c] = round ? Math.floor(sum / area + 0.5) : sum / area;
            }
        }
    }
}

// a and b weighted: a itself where the weight is 0, whatever b is.
const lerp = (a, b, weight) => (weight > 0 ? a + (b - a) * weight : a);
