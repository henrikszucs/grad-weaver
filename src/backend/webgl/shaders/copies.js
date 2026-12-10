// The shaders of a WebGL device's copies (device/copies.js): all the texels of a texture into
// another, as they are; or a range of them into a range of another. The sizes that a copy's
// program does not depend on are uniforms of the dialect's index type, so that one program serves
// every copy that differs only in them.

import { copyTexel, fetchTexel, outputTypeOf, samplerOf, zeroTexel } from "../glsl/index.js";

// The lines before main(): the source texture, the uniforms named, and the one output.
const prologue = (glsl, uniforms) => glsl.prologue(
    [`uniform highp ${samplerOf(glsl.target.texels)} input0;`, ...uniforms.map((name) => `uniform highp ${glsl.index} ${name};`)],
    [`highp ${outputTypeOf(glsl.target.texels)} result0`]
);

// The source of a fragment shader that copies the first `count` texels of a texture of `width`
// by `height` texels into one laid out for `count` values, as they are.
export function copySource(glsl, count, width, height) {
    const { texels } = glsl.target;
    const output = glsl.output();
    return [
        ...prologue(glsl, []),
        "void main() {",
        ...glsl.valueIndex(count, [`${output} = ${zeroTexel(texels)};`]),
        `    ${output} = ${copyTexel(texels, fetchTexel(glsl.version, "input0", width, height))};`,
        "}"
    ].join("\n");
}

// The source of a fragment shader that copies the first `copyCount` texels of a texture into one
// as wide, `copyWidth` texels, as they are: each pixel its own texel (on GLSL ES 1.00 at its
// centre, divided by the source's width and `copyHeight`), zeros past `copyCount` (uniforms).
export function copyAlikeSource(glsl) {
    const { texels } = glsl.target;
    const output = glsl.output();
    const fetch = glsl.version === 2 ? "texelFetch(input0, ivec2(gl_FragCoord.xy), 0)" : "texture2D(input0, gl_FragCoord.xy / vec2(copyWidth, copyHeight))";
    return [
        ...prologue(glsl, glsl.version === 2 ? ["copyWidth", "copyCount"] : ["copyWidth", "copyHeight", "copyCount"]),
        "void main() {",
        glsl.pixelIndex("copyWidth"),
        "    if (i >= copyCount) {",
        `        ${output} = ${zeroTexel(texels)};`,
        "        return;",
        "    }",
        `    ${output} = ${copyTexel(texels, fetch)};`,
        "}"
    ].join("\n");
}

// The source of a fragment shader that copies a range of texels of a texture of `width` by
// `height` texels into a range of a texture `copyWidth` texels wide: texels [copyStart, copyEnd)
// of the output (uniforms) from the texels `copyShift` before them; it discards the others, which
// keep their values.
export function copyRangeSource(glsl, width, height) {
    const { texels } = glsl.target;
    return [
        ...prologue(glsl, ["copyWidth", "copyStart", "copyEnd", "copyShift"]),
        "void main() {",
        glsl.pixelIndex("copyWidth"),
        "    if (i < copyStart || i >= copyEnd) {",
        "        discard;",
        "    }",
        "    i -= copyShift;",
        `    ${glsl.output()} = ${copyTexel(texels, fetchTexel(glsl.version, "input0", width, height))};`,
        "}"
    ].join("\n");
}
