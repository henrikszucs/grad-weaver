// The first lines of the shaders written outside the dialect's source() (pixels.js), as functions
// of a Glsl: its prologue(), valueIndex() and output() (dialect.js), which these only call.

// The lines before main(): `output` is the declaration of the one output on GLSL ES 3.00 ("highp
// uvec4 result0", say), or null.
export const prologue = (glsl, declarations, output = null) => glsl.prologue(declarations, output === null ? [] : [output]);

// The first lines of main() in a texture laid out for `count` values: the index `i` of the
// pixel's value, and `early`, a statement, then the end, where the pixel holds none.
export const valueIndex = (glsl, count, early) => glsl.valueIndex(count, [early]);

// What the one output is written to: result0 on GLSL ES 3.00, gl_FragColor on 1.00.
export const outputOf = (glsl) => glsl.output();
