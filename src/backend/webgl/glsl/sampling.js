// How fromPixels()'s shader (pixels.js) finds a value of the resized image
// (core/tensor/resize.js; the plans: docs/plans/done/2026-12-03-resizing-pixels.md,
// -nearest-pixels.md and -area-pixels.md): the image's own pixel, four of them weighted
// (bilinear), the one under the centre (nearest) or the mean of those the target pixel's square
// covers (area); 0 where "contain" leaves a target pixel outside the image, which is told by the
// pixel's column and row (resize.inside), whole numbers. Nearest's index is whole-number
// arithmetic: ints on GLSL ES 3.00; on 1.00 floats where every number of it stays below 2^24, and
// otherwise read from a table that the host worked out (nearestTables()), so that it is the host's
// index at any size.

import { nearestIndex } from "../../../core/tensor/resize.js";
import { textureLayout } from "../device/textures.js";
import { fetchTexel } from "./texels.js";

// A number as a GLSL float literal.
export const real = (value) => (Number.isInteger(value) ? `${value}.0` : String(value));

// a and b weighted: a itself where the weight is 0, whatever b is (core/tensor/resize.js lerp).
const LERP = "float pixelLerp(float a, float b, float w) {\n    return w > 0.0 ? a + (b - a) * w : a;\n}";

// The floor of a whole-number quotient, for nearest's index (core/tensor/resize.js
// nearestIndex()): in ints on GLSL ES 3.00, in floats on 1.00, exact below 2^24.
const FLOOR_DIVIDE = {
    "2": "int pixelFloorDivide(int n, int d) {\n    return n >= 0 ? n / d : -((d - 1 - n) / d);\n}",
    "1": [
        "float pixelFloorDivide(float n, float d) {",
        "    float q = floor(n / d);",
        "    float r = n - q * d;",
        "    if (r < 0.0) {",
        "        q -= 1.0;",
        "    } else if (r >= d) {",
        "        q += 1.0;",
        "    }",
        "    return q;",
        "}"
    ].join("\n")
};

// Below this, float32 holds every whole number.
const EXACT = 2 ** 24;

/**
 * True where GLSL ES 1.00 works out nearest's index along an axis exactly in floats: every whole
 * number of pixelFloorDivide((2t + 1 - target) * A + source * B, 2B), for each t, is below 2^24
 * (the dividend, and the quotient times the divisor, which is within the divisor of it).
 */
export function nearestInFloats(target, source, [a, b]) {
    return (target - 1) * a + source * b + 2 * b < EXACT;
}

/**
 * The tables of nearest's indices that a GLSL ES 1.00 shader reads where float arithmetic would
 * not be exact (nearestInFloats()): for the columns and for the rows, each null, or { data, width,
 * height, count }: an RGBA8 texture's bytes, laid out as a tensor's values are (textureLayout()),
 * texel t the source index of target pixel t, kept inside the image, its low byte in red and its
 * high byte in green. Nothing on GLSL ES 3.00, whose ints hold the numbers, nor without nearest.
 */
export function nearestTables({ version, maxTextureSize }, { width, height }, resize) {
    if (version !== 1 || resize.interpolation !== "nearest") {
        return [null, null];
    }
    return [[resize.width, width, resize.scales[0]], [resize.height, height, resize.scales[1]]].map(([target, source, scale]) => {
        if (nearestInFloats(target, source, scale)) {
            return null;
        }
        const layout = textureLayout(target, maxTextureSize);
        const data = new Uint8Array(layout.width * layout.height * 4);
        for (let t = 0; t < target; t++) {
            const index = Math.min(Math.max(nearestIndex(t, target, source, scale), 0), source - 1);
            data[t * 4] = index & 255;
            data[t * 4 + 1] = index >> 8;
        }
        return { data, ...layout, "count": target };
    });
}

// The condition that target pixel (tx, ty) is outside the image ("contain"): its column or its
// row is not among those whose centres are inside (resize.inside).
function outsideOf(glsl, { inside }) {
    const n = (value) => glsl.literal(value);
    return `tx < ${n(inside[0][0])} || tx > ${n(inside[0][1])} || ty < ${n(inside[1][0])} || ty > ${n(inside[1][1])}`;
}

// `lines`, which set `value`, after its declaration as 0; for "contain", only inside the image.
function padded(glsl, resize, lines) {
    return [
        "    float value = 0.0;",
        ...(resize.padded ? [`    if (!(${outsideOf(glsl, resize)})) {`, ...lines.map((line) => `        ${line}`), "    }"] : lines.map((line) => `    ${line}`))
    ];
}

// The lines that give `value` with nearest: the source pixel under the centre of target pixel
// (tx, ty), its index in whole numbers (nearestIndex()) or from a table (nearestTables(), the
// samplers after the image's, in order).
function nearestLines(glsl, image, resize) {
    const n = (value) => (glsl.version === 2 ? String(value) : real(value));
    const tables = nearestTables(glsl.target, image, resize);
    let unit = 0;
    const axis = (k, t, target, source, [a, b]) => {
        if (tables[k] === null) {
            const divide = glsl.helper("pixelFloorDivide", () => FLOOR_DIVIDE[glsl.version]);
            return `${divide}((${n(2)} * ${t} + (${n(1 - target)})) * ${n(a)} + ${n(source * b)}, ${n(2 * b)})`;
        }
        unit += 1;
        const sampler = `input${unit}`;
        const read = glsl.helper(`pixelIndex${unit}`, () => [
            `uniform highp sampler2D ${sampler};`,
            `float pixelIndex${unit}(float i) {`,
            `    vec4 bytes = floor(${fetchTexel(1, sampler, tables[k].width, tables[k].height)} * 255.0 + 0.5);`,
            "    return bytes.r + bytes.g * 256.0;",
            "}"
        ].join("\n"));
        return `${read}(${t})`;
    };
    const clamp = (name, last) => `clamp(${name}, ${n(0)}, ${n(last)})`;
    return padded(glsl, resize, [
        `${glsl.index} ix = ${axis(0, "tx", resize.width, image.width, resize.scales[0])};`,
        `${glsl.index} iy = ${axis(1, "ty", resize.height, image.height, resize.scales[1])};`,
        `value = tap(${clamp("ix", image.width - 1)}, ${clamp("iy", image.height - 1)}, c);`
    ]);
}

// The lines that give `value` with area: the mean of the source pixels that the square of target
// pixel (tx, ty) covers, clipped to the image, each weighted by the part covered, in the order the
// host adds them (core/tensor/resize.js sampleArea()).
function areaLines(glsl, { width, height }, resize) {
    const { sx, sy, x0, y0 } = resize;
    const v2 = glsl.version === 2;
    const toFloat = (name) => (v2 ? `float(${name})` : name);
    const whole = (name) => (v2 ? `int(${name})` : name);
    const { index } = glsl;
    return padded(glsl, resize, [
        `float areaLeft = ${toFloat("tx")} * ${real(sx)} + ${real(x0)};`,
        `float areaTop = ${toFloat("ty")} * ${real(sy)} + ${real(y0)};`,
        "float areaLow = max(areaTop, 0.0);",
        `float areaHigh = min(areaTop + ${real(sy)}, ${real(height)});`,
        "float areaFirst = max(areaLeft, 0.0);",
        `float areaLast = min(areaLeft + ${real(sx)}, ${real(width)});`,
        "float areaSum = 0.0;",
        "float areaCovered = 0.0;",
        `${index} areaRow0 = ${whole("floor(areaLow)")};`,
        `${index} areaColumn0 = ${whole("floor(areaFirst)")};`,
        `${glsl.loop("areaJ", Math.ceil(sy) + 1)} {`,
        `    float areaRow = ${toFloat("areaRow0 + areaJ")};`,
        "    if (areaRow >= areaHigh) {",
        "        break;",
        "    }",
        "    float areaTall = min(areaHigh, areaRow + 1.0) - max(areaLow, areaRow);",
        `    ${glsl.loop("areaK", Math.ceil(sx) + 1)} {`,
        `        float areaColumn = ${toFloat("areaColumn0 + areaK")};`,
        "        if (areaColumn >= areaLast) {",
        "            break;",
        "        }",
        "        float areaWeight = (min(areaLast, areaColumn + 1.0) - max(areaFirst, areaColumn)) * areaTall;",
        "        areaSum += tap(areaColumn0 + areaK, areaRow0 + areaJ, c) * areaWeight;",
        "        areaCovered += areaWeight;",
        "    }",
        "}",
        "value = areaSum / areaCovered;"
    ]);
}

// True where a resize leaves the image as it is: each value its own pixel's.
function ownPixels({ width, height }, { sx, sy, bx, by, padded: contained, "width": targetWidth, "height": targetHeight }) {
    return sx === 1 && sy === 1 && bx === 0 && by === 0 && !contained && targetWidth === width && targetHeight === height;
}

/**
 * The lines that give `value`, channel c of target pixel (tx, ty) of an image of `width` by
 * `height`, resized as `resize` says (core/tensor/resize.js): the image's own pixel, or four of
 * them weighted, or the one under the centre (nearest), or the mean of those its square covers
 * (area), or 0 outside the image. They call tap(x, y, c) of pixels.js.
 */
export function sampleLines(glsl, { width, height }, resize) {
    const { sx, sy, bx, by } = resize;
    if (ownPixels({ width, height }, resize)) {
        return ["    float value = tap(tx, ty, c);"];
    }
    if (resize.interpolation === "nearest") {
        return nearestLines(glsl, { width, height }, resize);
    }
    if (resize.interpolation === "area") {
        return areaLines(glsl, { width, height }, resize);
    }
    const lerp = glsl.helper("pixelLerp", () => LERP);
    const v2 = glsl.version === 2;
    const toFloat = (name) => (v2 ? `float(${name})` : name);
    const clamped = (name, plus, last) => (v2 ? `clamp(int(${name})${plus ? " + 1" : ""}, 0, ${last})` : `clamp(${name}${plus ? " + 1.0" : ""}, 0.0, ${real(last)})`);
    const index = glsl.index;
    return padded(glsl, resize, [
        `float px = ${toFloat("tx")} * ${real(sx)} + ${real(bx)};`,
        `float py = ${toFloat("ty")} * ${real(sy)} + ${real(by)};`,
        "float xa = floor(px);",
        "float ya = floor(py);",
        "float fx = px - xa;",
        "float fy = py - ya;",
        `${index} x1 = ${clamped("xa", false, width - 1)};`,
        `${index} x2 = ${clamped("xa", true, width - 1)};`,
        `${index} y1 = ${clamped("ya", false, height - 1)};`,
        `${index} y2 = ${clamped("ya", true, height - 1)};`,
        `value = ${lerp}(${lerp}(tap(x1, y1, c), tap(x2, y1, c), fx), ${lerp}(tap(x1, y2, c), tap(x2, y2, c), fx), fy);`
    ]);
}

/**
 * The tables that the shader of a resize reads after the image, in the order of its samplers
 * input1, ... (nearestTables(); none at the image's own size, where sampleLines() reads its pixel).
 */
export function tablesOf(target, image, resize) {
    return ownPixels(image, resize) ? [] : nearestTables(target, image, resize).filter((table) => table !== null);
}
