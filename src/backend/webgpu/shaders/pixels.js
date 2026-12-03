// The shaders between pixels and values on WebGPU (device/pixels.js; the plans:
// docs/plans/done/2026-12-03-tensors-on-resources.md and done/2026-12-03-resizing-pixels.md):
// a compute shader that writes an image's pixels into a tensor's buffer, resized where asked,
// and a render shader that draws a tensor's values into a texture. A pixel's channels are its
// stored numbers: an 8-bit format's 0 to 255 (a loaded value times 255, rounded), a float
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

// A number as a WGSL float literal.
const real = (value) => (Number.isInteger(value) ? `${value}.0` : String(value));

// The lines that give `value` with nearest: the source pixel under the centre of target pixel
// (tx, ty), its index in whole numbers (core/tensor/resize.js nearestIndex()), or 0 outside the
// image ("contain").
function nearestLines({ width, height }, { width: targetWidth, height: targetHeight, padded, scales }) {
    const axis = (t, target, source, [a, b]) => `pixelFloorDivide((2i * i32(${t}) + (${1 - target}i)) * ${a}i + ${source * b}i, ${2 * b}i)`;
    const lines = [
        `    let ix = ${axis("tx", targetWidth, width, scales[0])};`,
        `    let iy = ${axis("ty", targetHeight, height, scales[1])};`
    ];
    if (!padded) {
        return [...lines, `    var value = tap(clamp(ix, 0i, ${width - 1}i), clamp(iy, 0i, ${height - 1}i), c);`];
    }
    return [
        ...lines,
        "    var value = 0.0;",
        `    if (ix >= 0i && ix < ${width}i && iy >= 0i && iy < ${height}i) {`,
        "        value = tap(ix, iy, c);",
        "    }"
    ];
}

// The lines that give `value` with area: the mean of the source pixels that the square of target
// pixel (tx, ty) covers, clipped to the image, each weighted by the part covered, in the order the
// host adds them (core/tensor/resize.js sampleArea()); 0 where its centre is outside ("contain").
function areaLines({ width, height }, { sx, sy, x0, y0, padded }) {
    const sum = [
        "let areaLow = max(areaTop, 0.0);",
        `let areaHigh = min(areaTop + ${real(sy)}, ${real(height)});`,
        "let areaFirst = max(areaLeft, 0.0);",
        `let areaLast = min(areaLeft + ${real(sx)}, ${real(width)});`,
        "var areaSum = 0.0;",
        "var areaCovered = 0.0;",
        "let areaRow0 = i32(floor(areaLow));",
        "let areaColumn0 = i32(floor(areaFirst));",
        `for (var areaJ = 0i; areaJ < ${Math.ceil(sy) + 1}i; areaJ++) {`,
        "    let areaRow = f32(areaRow0 + areaJ);",
        "    if (areaRow >= areaHigh) {",
        "        break;",
        "    }",
        "    let areaTall = min(areaHigh, areaRow + 1.0) - max(areaLow, areaRow);",
        `    for (var areaK = 0i; areaK < ${Math.ceil(sx) + 1}i; areaK++) {`,
        "        let areaColumn = f32(areaColumn0 + areaK);",
        "        if (areaColumn >= areaLast) {",
        "            break;",
        "        }",
        "        let areaWeight = (min(areaLast, areaColumn + 1.0) - max(areaFirst, areaColumn)) * areaTall;",
        "        areaSum += tap(areaColumn0 + areaK, areaRow0 + areaJ, c) * areaWeight;",
        "        areaCovered += areaWeight;",
        "    }",
        "}",
        "value = areaSum / areaCovered;"
    ];
    const [centreX, centreY] = [`areaLeft + ${real(sx / 2)}`, `areaTop + ${real(sy / 2)}`];
    const outside = `${centreX} < 0.0 || ${centreX} >= ${real(width)} || ${centreY} < 0.0 || ${centreY} >= ${real(height)}`;
    return [
        `    let areaLeft = f32(tx) * ${real(sx)} + ${real(x0)};`,
        `    let areaTop = f32(ty) * ${real(sy)} + ${real(y0)};`,
        "    var value = 0.0;",
        ...(padded ? [`    if (!(${outside})) {`, ...sum.map((line) => `        ${line}`), "    }"] : sum.map((line) => `    ${line}`))
    ];
}

// The lines that give `value`, channel c of target pixel (tx, ty), resized as `resize` says
// (core/tensor/resize.js): the image's own pixel, or four of them weighted (as the host weighs
// them), or the one under the centre (nearest), or the mean of those its square covers (area), or
// 0 outside the image ("contain").
function sampleLines({ width, height }, resize) {
    const { sx, sy, bx, by, padded } = resize;
    if (sx === 1 && sy === 1 && bx === 0 && by === 0 && !padded && resize.width === width && resize.height === height) {
        return ["    var value = tap(i32(tx), i32(ty), c);"];
    }
    if (resize.interpolation === "nearest") {
        return nearestLines({ width, height }, resize);
    }
    if (resize.interpolation === "area") {
        return areaLines({ width, height }, resize);
    }
    const interpolate = [
        "let xa = floor(px);",
        "let ya = floor(py);",
        `let x1 = clamp(i32(xa), 0i, ${width - 1}i);`,
        `let x2 = clamp(i32(xa) + 1i, 0i, ${width - 1}i);`,
        `let y1 = clamp(i32(ya), 0i, ${height - 1}i);`,
        `let y2 = clamp(i32(ya) + 1i, 0i, ${height - 1}i);`,
        "value = pixelLerp(pixelLerp(tap(x1, y1, c), tap(x2, y1, c), px - xa), pixelLerp(tap(x1, y2, c), tap(x2, y2, c), px - xa), py - ya);"
    ];
    const outside = `px < -0.5 || px >= ${real(width - 0.5)} || py < -0.5 || py >= ${real(height - 0.5)}`;
    return [
        `    let px = f32(tx) * ${real(sx)} + ${real(bx)};`,
        `    let py = f32(ty) * ${real(sy)} + ${real(by)};`,
        "    var value = 0.0;",
        ...(padded ? [`    if (!(${outside})) {`, ...interpolate.map((line) => `        ${line}`), "    }"] : interpolate.map((line) => `    ${line}`))
    ];
}

/**
 * The source of a compute shader that writes the values of an image into a tensor's buffer of
 * `dtype` (output0), [height, width, channels] of the size `resize` gives (resize.js), from its
 * value `start` on (the uniform `range.x`), and the workgroups to dispatch. The image is a
 * texture of `width` by `height` (image), whose channels R, G, B and A are the first `channels`
 * values of a pixel; `normalized` for an 8-bit format, whose loaded values are times 255; `round`
 * for an integer dtype, which takes the nearest integer.
 */
export function fromPixelsShader(target, { width, height, channels, normalized, dtype, resize, round }) {
    const shader = new Shader(target);
    const size = resize.width * resize.height * channels;
    const { workgroups, stride } = gridFor(size, WORKGROUP, shader.maxWorkgroups);
    const value = shader.store(shader.convert("value", "float32", dtype), dtype);
    const lines = [
        "@group(0) @binding(0) var image: texture_2d<f32>;",
        `@group(0) @binding(1) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`,
        "@group(0) @binding(2) var<uniform> range: vec4<u32>;",
        "",
        "// Channel c of the image's pixel (x, y), as its stored number.",
        "fn tap(x: i32, y: i32, c: u32) -> f32 {",
        `    return ${normalized ? "floor(textureLoad(image, vec2<i32>(x, y), 0)[c] * 255.0 + 0.5)" : "textureLoad(image, vec2<i32>(x, y), 0)[c]"};`,
        "}",
        "",
        "// The floor of a whole-number quotient, for nearest's index.",
        "fn pixelFloorDivide(n: i32, d: i32) -> i32 {",
        "    return select(-((d - 1i - n) / d), n / d, n >= 0i);",
        "}",
        "",
        "// a and b weighted: a itself where the weight is 0, whatever b is.",
        "fn pixelLerp(a: f32, b: f32, w: f32) -> f32 {",
        "    return select(a, a + (b - a) * w, w > 0.0);",
        "}",
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3<u32>) {",
        `    let j = id.x + id.y * ${stride}u;`,
        `    if (j >= ${size}u) {`,
        "        return;",
        "    }",
        `    let p = j / ${channels}u;`,
        `    let c = j - p * ${channels}u;`,
        `    let ty = p / ${resize.width}u;`,
        `    let tx = p - ty * ${resize.width}u;`,
        ...sampleLines({ width, height }, resize),
        ...(round ? ["    value = floor(value + 0.5);"] : []),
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
