// The first lines of the shaders written outside the dialect's source() (copies.js, pixels.js):
// the version, the precisions, the helpers the shader used and its declarations; the index of
// the value a pixel holds; and the name of the one output.

import { textureLayout } from "../device/textures.js";

// The lines before main(): `output` is the declaration of the output on GLSL ES 3.00 ("highp
// uvec4 result0", say), or null; GLSL ES 1.00 writes gl_FragColor. After the body is made, which
// adds helpers.
export function prologue(glsl, declarations, output = null) {
    return [
        ...(glsl.version === 2 ? ["#version 300 es", "precision highp float;", "precision highp int;"] : ["precision highp float;"]),
        ...glsl.helpers,
        ...declarations,
        ...(glsl.version === 2 && output !== null ? [`layout(location = 0) out ${output};`] : [])
    ];
}

// The first lines of main() in a texture laid out for `count` values: the index `i` of the
// pixel's value, and `early`, a statement, then the end, where the pixel holds none.
export function valueIndex(glsl, count, early) {
    const { width } = textureLayout(count, glsl.target.maxTextureSize);
    return [
        glsl.version === 2
            ? `    int i = int(gl_FragCoord.y) * ${width} + int(gl_FragCoord.x);`
            : `    float i = floor(gl_FragCoord.y) * ${glsl.literal(width)} + floor(gl_FragCoord.x);`,
        `    if (i >= ${glsl.literal(count)}) {`,
        `        ${early}`,
        "        return;",
        "    }"
    ];
}

// What the one output is written to: result0 on GLSL ES 3.00, gl_FragColor on 1.00.
export const outputOf = (glsl) => (glsl.version === 2 ? "result0" : "gl_FragColor");
