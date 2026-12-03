// The shaders between pixels and values (device/pixels.js; the plan:
// docs/plans/done/2026-12-03-tensors-on-resources.md): an image's pixels into a tensor's values,
// and a tensor's values into the pixels of a texture or a canvas. A pixel's channels are its stored numbers: an 8-bit format's 0 to 255
// (a sampled value times 255, rounded), a float format's values as they are.

import { outputOf, prologue, valueIndex } from "./heads.js";
import { encodeTexel, outputTypeOf, zeroTexel } from "./texels.js";
import { convert, widen } from "./values.js";

const CHANNELS = ["r", "g", "b", "a"];

/**
 * The source of a fragment shader that writes the values of an image, [height, width, channels],
 * into a tensor's texture of `count` values of `dtype`, at its values [pixelsStart, pixelsEnd)
 * (uniforms); it discards the others. The image is a texture of `width` by `height` pixels
 * (input0), whose channels R, G, B and A are the first `channels` values of a pixel;
 * `normalized` for an 8-bit format, whose sampled values are times 255.
 */
export function fromPixelsSource(glsl, { count, width, height, channels, normalized, dtype }) {
    const { index } = glsl;
    const output = outputOf(glsl);
    const fetch = glsl.version === 2
        ? "texelFetch(input0, ivec2(x, y), 0)"
        : `texture2D(input0, vec2((x + 0.5) / ${glsl.literal(width)}, (y + 0.5) / ${glsl.literal(height)}))`;
    const channel = (k) => (k === channels - 1 ? `texel.${CHANNELS[k]}` : `(c == ${glsl.literal(k)} ? texel.${CHANNELS[k]} : ${channel(k + 1)})`);
    const body = [
        "    if (i < pixelsStart || i >= pixelsEnd) {",
        "        discard;",
        "    }",
        `    ${index} j = i - pixelsStart;`,
        `    ${index} p = ${glsl.div("j", channels)};`,
        `    ${index} c = j - p * ${glsl.literal(channels)};`,
        `    ${index} y = ${glsl.div("p", width)};`,
        `    ${index} x = p - y * ${glsl.literal(width)};`,
        `    vec4 texel = ${fetch};`,
        `    float value = ${channel(0)};`,
        ...(normalized ? ["    value = floor(value * 255.0 + 0.5);"] : []),
        `    ${output} = ${encodeTexel(glsl, convert(glsl, "value", "float32", dtype), glsl.computeOf(dtype))};`
    ];
    // After the body, whose conversions add helpers.
    const declarations = ["uniform highp sampler2D input0;", ...["pixelsStart", "pixelsEnd"].map((name) => `uniform highp ${index} ${name};`)];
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
