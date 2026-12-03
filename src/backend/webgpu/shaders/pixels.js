// The shaders between pixels and values on WebGPU (device/pixels.js; the plan:
// docs/plans/done/2026-12-03-tensors-on-resources.md): a compute shader that writes an image's pixels into a tensor's
// buffer, and a render shader that draws a tensor's values into a texture. A pixel's channels are
// its stored numbers: an 8-bit format's 0 to 255 (a loaded value times 255, rounded), a float
// format's values as they are.

import { gridFor } from "../wgsl/indexing.js";
import { Shader, WORKGROUP } from "../wgsl/shader.js";

// A value as an 8-bit pixel stores it: rounded, 0 to 255, NaN as 0, divided by 255.
const PIXEL_BYTE = [
    "fn pixelByte(v: f32) -> f32 {",
    "    if ((bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u) {",
    "        return 0.0;",
    "    }",
    "    return floor(clamp(v, 0.0, 255.0) + 0.5) / 255.0;",
    "}"
].join("\n");

/**
 * The source of a compute shader that writes the values of an image, [height, width, channels],
 * into a tensor's buffer of `dtype` (output0), from its value `start` on (the uniform `range.x`),
 * and the workgroups to dispatch. The image is a texture of `width` by `height` (image), whose
 * channels R, G, B and A are the first `channels` values of a pixel; `normalized` for an 8-bit
 * format, whose loaded values are times 255.
 */
export function fromPixelsShader(target, { width, height, channels, normalized, dtype }) {
    const shader = new Shader(target);
    const size = width * height * channels;
    const { workgroups, stride } = gridFor(size, WORKGROUP, shader.maxWorkgroups);
    const value = shader.store(shader.convert("value", "float32", dtype), dtype);
    const lines = [
        "@group(0) @binding(0) var image: texture_2d<f32>;",
        `@group(0) @binding(1) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`,
        "@group(0) @binding(2) var<uniform> range: vec4<u32>;",
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3<u32>) {",
        `    let j = id.x + id.y * ${stride}u;`,
        `    if (j >= ${size}u) {`,
        "        return;",
        "    }",
        `    let p = j / ${channels}u;`,
        `    let y = p / ${width}u;`,
        `    let texel = textureLoad(image, vec2<u32>(p - y * ${width}u, y), 0);`,
        `    let value = ${normalized ? `floor(texel[j - p * ${channels}u] * 255.0 + 0.5)` : `texel[j - p * ${channels}u]`};`,
        `    output0[range.x + j] = ${value};`,
        "}"
    ];
    return { "source": shader.source(lines), workgroups };
}

/**
 * The source of a render shader that draws a tensor, [height, width, channels] of `dtype` (its
 * buffer, input0), into a texture of `width` by `height` (vertex and fragment entry points): 1
 * channel as gray, 2 as gray and alpha, 3 as color, 4 as color and alpha, an absent alpha
 * opaque; row 0 at the top. `normalized` for an 8-bit target: each value rounded and kept within
 * 0 to 255 (NaN as 0), divided by 255; else as it is.
 */
export function toPixelsShader(target, { width, channels, normalized, dtype }) {
    const shader = new Shader(target);
    const reads = Array.from({ "length": channels }, (_, k) => [
        `    let read${k} = ${shader.load(`input0[p * ${channels}u + ${k}u]`, dtype)};`,
        `    let v${k} = ${normalized ? `pixelByte(${shader.widen(`read${k}`, dtype, "f32")})` : shader.widen(`read${k}`, dtype, "f32")};`
    ]).flat();
    const pixel = ["vec4<f32>(v0, v0, v0, 1.0)", "vec4<f32>(v0, v0, v0, v1)", "vec4<f32>(v0, v1, v2, 1.0)", "vec4<f32>(v0, v1, v2, v3)"][channels - 1];
    const lines = [
        ...(normalized ? [PIXEL_BYTE, ""] : []),
        `@group(0) @binding(0) var<storage, read> input0: array<${shader.layout(dtype).storage}>;`,
        "",
        "@vertex",
        "fn vertex(@builtin(vertex_index) corner: u32) -> @builtin(position) vec4<f32> {",
        "    return vec4<f32>(f32((corner & 1u) << 2u) - 1.0, f32((corner & 2u) << 1u) - 1.0, 0.0, 1.0);",
        "}",
        "",
        "@fragment",
        "fn fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {",
        `    let p = u32(position.y) * ${width}u + u32(position.x);`,
        ...reads,
        `    return ${pixel};`,
        "}"
    ];
    return shader.source(lines);
}
