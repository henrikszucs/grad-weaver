// The shader of randomUniform: Philox4x32-10 in WGSL, giving bit for bit the host's numbers
// (see core/random.js and ops/definitions/random.js).

import { sizeOf } from "../../../core/graph/shape.js";
import { hashString } from "../../../core/random.js";
import { gridFor, Shader, WORKGROUP } from "../wgsl/index.js";

// Philox4x32-10, as philox() in core/random.js computes it. WGSL has no 64-bit integers, so the
// high half of a product is put together from products of 16-bit halves, which are exact.
// attention-dropout.js draws with it too.
export const PHILOX = [
    "fn mulHigh(a: u32, b: u32) -> u32 {",
    "    let a0 = a & 0xffffu;",
    "    let a1 = a >> 16u;",
    "    let b0 = b & 0xffffu;",
    "    let b1 = b >> 16u;",
    "    let low = a0 * b0;",
    "    let cross0 = a0 * b1;",
    "    let cross1 = a1 * b0;",
    "    let carry = ((low >> 16u) + (cross0 & 0xffffu) + (cross1 & 0xffffu)) >> 16u;",
    "    return a1 * b1 + (cross0 >> 16u) + (cross1 >> 16u) + carry;",
    "}",
    "",
    "fn philox(counter: vec4u, key: vec2u) -> vec4u {",
    "    var c = counter;",
    "    var k = key;",
    "    for (var r = 0u; r < 10u; r++) {",
    "        if (r > 0u) {",
    "            k = k + vec2u(0x9e3779b9u, 0xbb67ae85u);",
    "        }",
    "        let high0 = mulHigh(0xd2511f53u, c.x);",
    "        let low0 = 0xd2511f53u * c.x;",
    "        let high1 = mulHigh(0xcd9e8d57u, c.z);",
    "        let low1 = 0xcd9e8d57u * c.z;",
    "        c = vec4u(high1 ^ c.y ^ k.x, low1, high0 ^ c.w ^ k.y, low0);",
    "    }",
    "    return c;",
    "}"
].join("\n");

// One invocation per element, which computes its block (see ops/definitions/random.js). The
// numbers are bit for bit the host's: the same integers, and a conversion that float32 holds
// exactly.
export function randomUniformShader(node, target) {
    const shader = new Shader(target);
    const count = sizeOf(node.output.shape);
    const grid = gridFor(count, WORKGROUP, shader.maxWorkgroups);
    const { seed, stream } = node.attrs;
    const lines = [
        ...shader.buffers([node.inputs[0].dtype], [node.output.dtype]),
        "",
        PHILOX,
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        `    let i = id.x + id.y * ${grid.stride}u;`,
        `    if (i >= ${count}u) {`,
        "        return;",
        "    }",
        `    let words = philox(vec4u(i / 4u, 0u, input0[0], 0u), vec2u(${seed}u, ${hashString(stream)}u));`,
        // The top 24 bits, times 2^-24.
        "    output0[i] = f32(words[3u - i % 4u] >> 8u) * 5.9604644775390625e-8;",
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": grid.workgroups, count };
}
