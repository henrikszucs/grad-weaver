// The shaders between pixels and values (device/pixels.js; the plans:
// docs/plans/done/2026-12-03-tensors-on-resources.md and done/2026-12-03-resizing-pixels.md):
// an image's pixels into a tensor's values, resized where asked, and a tensor's values into the
// pixels of a texture or a canvas. A pixel's channels are its stored numbers: an 8-bit format's 0
// to 255 (a sampled value times 255, rounded), a float format's values as they are.

import { outputOf, prologue, valueIndex } from "./heads.js";
import { encodeTexel, outputTypeOf, zeroTexel } from "./texels.js";
import { convert, widen } from "./values.js";

const CHANNELS = ["r", "g", "b", "a"];

// A number as a GLSL float literal.
const real = (value) => (Number.isInteger(value) ? `${value}.0` : String(value));

// a and b weighted: a itself where the weight is 0, whatever b is (core/tensor/resize.js lerp).
const LERP = "float pixelLerp(float a, float b, float w) {\n    return w > 0.0 ? a + (b - a) * w : a;\n}";

// The function that reads channel c of the image's pixel (x, y) as its stored number, after the
// declaration of input0, which it reads.
function tapFunction(glsl, { width, height, channels, normalized }) {
    const channel = (k) => (k === channels - 1 ? `texel.${CHANNELS[k]}` : `(c == ${glsl.literal(k)} ? texel.${CHANNELS[k]} : ${channel(k + 1)})`);
    const [type, fetch] = glsl.version === 2
        ? ["int", "texelFetch(input0, ivec2(x, y), 0)"]
        : ["float", `texture2D(input0, vec2((x + 0.5) / ${real(width)}, (y + 0.5) / ${real(height)}))`];
    return [
        `float tap(${type} x, ${type} y, ${type} c) {`,
        `    vec4 texel = ${fetch};`,
        `    float value = ${channel(0)};`,
        `    return ${normalized ? "floor(value * 255.0 + 0.5)" : "value"};`,
        "}"
    ];
}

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

// The lines that give `value` with nearest: the source pixel under the centre of target pixel
// (tx, ty), its index in whole numbers (nearestIndex()), or 0 outside the image ("contain").
function nearestLines(glsl, { width, height }, { width: targetWidth, height: targetHeight, padded, scales }) {
    const divide = glsl.helper("pixelFloorDivide", () => FLOOR_DIVIDE[glsl.version]);
    const { index } = glsl;
    const n = (value) => (glsl.version === 2 ? String(value) : real(value));
    const axis = (t, target, source, [a, b]) => `${divide}((${n(2)} * ${t} + (${n(1 - target)})) * ${n(a)} + ${n(source * b)}, ${n(2 * b)})`;
    const clamp = (name, last) => `clamp(${name}, ${n(0)}, ${n(last)})`;
    const lines = [
        `    ${index} ix = ${axis("tx", targetWidth, width, scales[0])};`,
        `    ${index} iy = ${axis("ty", targetHeight, height, scales[1])};`
    ];
    if (!padded) {
        return [...lines, `    float value = tap(${clamp("ix", width - 1)}, ${clamp("iy", height - 1)}, c);`];
    }
    return [
        ...lines,
        "    float value = 0.0;",
        `    if (ix >= ${n(0)} && ix < ${n(width)} && iy >= ${n(0)} && iy < ${n(height)}) {`,
        "        value = tap(ix, iy, c);",
        "    }"
    ];
}

// The lines that give `value`, channel c of target pixel (tx, ty), resized as `resize` says
// (core/tensor/resize.js): the image's own pixel, or four of them weighted, or the one under the
// centre (nearest), or 0 outside the image ("contain").
function sampleLines(glsl, { width, height }, resize) {
    const { sx, sy, bx, by, padded } = resize;
    if (sx === 1 && sy === 1 && bx === 0 && by === 0 && !padded && resize.width === width && resize.height === height) {
        return ["    float value = tap(tx, ty, c);"];
    }
    if (resize.nearest) {
        return nearestLines(glsl, { width, height }, resize);
    }
    const lerp = glsl.helper("pixelLerp", () => LERP);
    const v2 = glsl.version === 2;
    const toFloat = (name) => (v2 ? `float(${name})` : name);
    const clamped = (name, plus, last) => (v2 ? `clamp(int(${name})${plus ? " + 1" : ""}, 0, ${last})` : `clamp(${name}${plus ? " + 1.0" : ""}, 0.0, ${real(last)})`);
    const index = glsl.index;
    const interpolate = [
        "float xa = floor(px);",
        "float ya = floor(py);",
        "float fx = px - xa;",
        "float fy = py - ya;",
        `${index} x1 = ${clamped("xa", false, width - 1)};`,
        `${index} x2 = ${clamped("xa", true, width - 1)};`,
        `${index} y1 = ${clamped("ya", false, height - 1)};`,
        `${index} y2 = ${clamped("ya", true, height - 1)};`,
        `value = ${lerp}(${lerp}(tap(x1, y1, c), tap(x2, y1, c), fx), ${lerp}(tap(x1, y2, c), tap(x2, y2, c), fx), fy);`
    ];
    const outside = `px < -0.5 || px >= ${real(width - 0.5)} || py < -0.5 || py >= ${real(height - 0.5)}`;
    return [
        `    float px = ${toFloat("tx")} * ${real(sx)} + ${real(bx)};`,
        `    float py = ${toFloat("ty")} * ${real(sy)} + ${real(by)};`,
        "    float value = 0.0;",
        ...(padded ? [`    if (!(${outside})) {`, ...interpolate.map((line) => `        ${line}`), "    }"] : interpolate.map((line) => `    ${line}`))
    ];
}

/**
 * The source of a fragment shader that writes the values of an image into a tensor's texture of
 * `count` values of `dtype`, [height, width, channels] of the size `resize` gives (resize.js), at
 * its values [pixelsStart, pixelsEnd) (uniforms); it discards the others. The image is a texture
 * of `width` by `height` pixels (input0), whose channels R, G, B and A are the first `channels`
 * values of a pixel; `normalized` for an 8-bit format, whose sampled values are times 255;
 * `round` for an integer dtype, which takes the nearest integer.
 */
export function fromPixelsSource(glsl, { count, width, height, channels, normalized, dtype, resize, round }) {
    const { index } = glsl;
    const output = outputOf(glsl);
    const body = [
        "    if (i < pixelsStart || i >= pixelsEnd) {",
        "        discard;",
        "    }",
        `    ${index} j = i - pixelsStart;`,
        `    ${index} p = ${glsl.div("j", channels)};`,
        `    ${index} c = j - p * ${glsl.literal(channels)};`,
        `    ${index} ty = ${glsl.div("p", resize.width)};`,
        `    ${index} tx = p - ty * ${glsl.literal(resize.width)};`,
        ...sampleLines(glsl, { width, height }, resize),
        ...(round ? ["    value = floor(value + 0.5);"] : []),
        `    ${output} = ${encodeTexel(glsl, convert(glsl, "value", "float32", dtype), glsl.computeOf(dtype))};`
    ];
    // After the body, whose conversions add helpers.
    const declarations = [
        "uniform highp sampler2D input0;",
        ...["pixelsStart", "pixelsEnd"].map((name) => `uniform highp ${index} ${name};`),
        ...tapFunction(glsl, { width, height, channels, normalized })
    ];
    return [
        ...prologue(glsl, declarations, `highp ${outputTypeOf(glsl.target.texels)} result0`),
        "void main() {",
        ...valueIndex(glsl, count, `${output} = ${zeroTexel(glsl.target.texels)};`),
        ...body,
        "}"
    ].join("\n");
}

/**
 * The source of a fragment shader that writes the values of a tensor, [height, width, channels]
 * of `dtype` (its texture of `count` values, input0), into the pixels of a target of `width` by
 * `height`: 1 channel as gray, 2 as gray and alpha, 3 as color, 4 as color and alpha, an absent
 * alpha opaque. `normalized` for an 8-bit target: each value rounded and limited to 0 to 255 (NaN
 * as 0), divided by 255; else as it is. `flip` where the target's row 0 is its bottom (a canvas),
 * so that the tensor's first row is its top.
 */
export function toPixelsSource(glsl, { count, width, height, channels, normalized, dtype, flip }) {
    const { index } = glsl;
    const declarations = glsl.input(0, { count, dtype });
    const type = glsl.computeOf(dtype);
    const reads = Array.from({ "length": channels }, (_, k) => {
        const value = widen(glsl, `read${k}`, dtype, "float");
        return [
            `    ${type} read${k} = input0_at(p * ${glsl.literal(channels)} + ${glsl.literal(k)});`,
            `    float v${k} = ${normalized ? `${glsl.use("pixelByte")}(${value})` : value};`
        ];
    }).flat();
    const pixel = ["vec4(v0, v0, v0, 1.0)", "vec4(v0, v0, v0, v1)", "vec4(v0, v1, v2, 1.0)", "vec4(v0, v1, v2, v3)"][channels - 1];
    const [row, column] = glsl.version === 2 ? ["int(gl_FragCoord.y)", "int(gl_FragCoord.x)"] : ["floor(gl_FragCoord.y)", "floor(gl_FragCoord.x)"];
    const body = [
        `    ${index} y = ${flip ? `${glsl.literal(height - 1)} - ${row}` : row};`,
        `    ${index} p = y * ${glsl.literal(width)} + ${column};`,
        ...reads,
        `    ${glsl.version === 2 ? "pixel" : "gl_FragColor"} = ${pixel};`
    ];
    return [...prologue(glsl, declarations, "highp vec4 pixel"), "void main() {", ...body, "}"].join("\n");
}
