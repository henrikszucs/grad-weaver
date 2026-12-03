// The shaders of a WebGL device's copies (device/copies.js): all the texels of a texture into
// another, as they are; or a range of them into a range of another.

import { prologue, outputOf, valueIndex } from "./heads.js";
import { copyTexel, fetchTexel, outputTypeOf, samplerOf, zeroTexel } from "./texels.js";

// The source of a fragment shader that copies the first `count` texels of a texture of `width`
// texels a row into one laid out for `count` values, as they are.
export function copySource(glsl, count, width) {
    const { texels } = glsl.target;
    const output = outputOf(glsl);
    return [
        ...prologue(glsl, [`uniform highp ${samplerOf(texels)} input0;`], `highp ${outputTypeOf(texels)} result0`),
        "void main() {",
        ...valueIndex(glsl, count, `${output} = ${zeroTexel(texels)};`),
        `    ${output} = ${copyTexel(texels, fetchTexel(glsl.version, "input0", width, Math.ceil(count / width)))};`,
        "}"
    ].join("\n");
}

// The source of a fragment shader that copies a range of texels of a texture of `width` by
// `height` texels into one laid out for `count` values: texels [copyStart, copyEnd) of the
// output (uniforms) from the texels `copyShift` before them; it discards the others, which keep
// their values.
export function copyRangeSource(glsl, count, width, height) {
    const { texels } = glsl.target;
    const output = outputOf(glsl);
    const declarations = [`uniform highp ${samplerOf(texels)} input0;`, ...["copyStart", "copyEnd", "copyShift"].map((name) => `uniform highp ${glsl.index} ${name};`)];
    return [
        ...prologue(glsl, declarations, `highp ${outputTypeOf(texels)} result0`),
        "void main() {",
        ...valueIndex(glsl, count, "discard;"),
        "    if (i < copyStart || i >= copyEnd) {",
        "        discard;",
        "    }",
        "    i -= copyShift;",
        `    ${output} = ${copyTexel(texels, fetchTexel(glsl.version, "input0", width, height))};`,
        "}"
    ].join("\n");
}
