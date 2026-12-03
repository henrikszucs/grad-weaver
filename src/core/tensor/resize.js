// Resizing in fromPixels() (`size` and `fit`; the plan: docs/plans/done/2026-12-03-resizing-
// pixels.md): where each pixel of the tensor samples the image, for the host (pixels.js) and the
// GPUs' shaders, which take these numbers as literals. Bilinear with half-pixel centres: target pixel (x, y) samples
// the source at (x * sx + bx, y * sy + by), in source pixels whose centres are whole numbers, the
// four nearest weighted by distance, the edges clamped.

const FITS = ["fill", "cover", "contain"];

/**
 * How an image of `width` by `height` becomes one of `size` ([height, width]) as `fit` asks:
 * { width, height, sx, sy, bx, by, padded }, the tensor's size, the source pixels per target
 * pixel and the offsets of the sampling, and whether target pixels outside the image are 0
 * ("contain"). Without `size`, the image's own size and every weight 0.
 */
export function resizing(width, height, size, fit = "fill") {
    if (!FITS.includes(fit)) {
        throw new TypeError(`"fit" is "fill", "cover" or "contain", not ${JSON.stringify(fit)}.`);
    }
    if (size === undefined) {
        return { width, height, "sx": 1, "sy": 1, "bx": 0, "by": 0, "padded": false };
    }
    if (!Array.isArray(size) || size.length !== 2 || !size.every((side) => Number.isInteger(side) && side > 0)) {
        throw new TypeError(`"size" is [height, width], two whole numbers of 1 or more, not ${JSON.stringify(size)}.`);
    }
    const [targetHeight, targetWidth] = size;
    let [sx, sy] = [width / targetWidth, height / targetHeight];
    if (fit === "cover") {
        sx = sy = Math.min(sx, sy);
    } else if (fit === "contain") {
        sx = sy = Math.max(sx, sy);
    }
    // The corner of the source region the target covers: inside the image for "cover", outside
    // it (a margin) for "contain".
    const [x0, y0] = [(width - targetWidth * sx) / 2, (height - targetHeight * sy) / 2];
    return { "width": targetWidth, "height": targetHeight, sx, sy, "bx": x0 + sx / 2 - 0.5, "by": y0 + sy / 2 - 0.5, "padded": fit === "contain" };
}

/**
 * The values of an image's pixels resized (resizing()): `read(x, y, channel)` reads a source
 * pixel's channel; resolves `channels` values of each target pixel into `values` from `start`
 * on. `round` for an integer dtype: the nearest integer, half up.
 */
export function sampleImage(read, sourceWidth, sourceHeight, resize, channels, values, start, round) {
    const { width, height, sx, sy, bx, by, padded } = resize;
    const clampX = (x) => Math.min(Math.max(x, 0), sourceWidth - 1);
    const clampY = (y) => Math.min(Math.max(y, 0), sourceHeight - 1);
    for (let y = 0; y < height; y++) {
        const py = y * sy + by;
        const ya = Math.floor(py);
        const fy = py - ya;
        for (let x = 0; x < width; x++) {
            const px = x * sx + bx;
            const xa = Math.floor(px);
            const fx = px - xa;
            const at = start + (y * width + x) * channels;
            if (padded && (px < -0.5 || px >= sourceWidth - 0.5 || py < -0.5 || py >= sourceHeight - 0.5)) {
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

// a and b weighted: a itself where the weight is 0, whatever b is.
const lerp = (a, b, weight) => (weight > 0 ? a + (b - a) * weight : a);
