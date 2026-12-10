// The shader of randomUniform (Philox4x32-10, as on the host: core/random.js) on WebGL. It needs
// 32-bit integers, which only "webgl2" has.

import { sizeOf } from "../../../core/graph/shape.js";
import { hashString } from "../../../core/random.js";
import { Glsl } from "../glsl/index.js";

// Philox4x32-10, as philox() in core/random.js computes it, from 16-bit halves as the WGSL shader
// does (webgpu/shaders/random.js), though GLSL ES 3.00 has umulExtended(): its high half is
// what the 16-bit products make exactly, wherever a driver lacks it.
const PHILOX = [
    "uint mulHigh(uint a, uint b) {",
    "    uint a0 = a & 0xffffu;",
    "    uint a1 = a >> 16u;",
    "    uint b0 = b & 0xffffu;",
    "    uint b1 = b >> 16u;",
    "    uint low = a0 * b0;",
    "    uint cross0 = a0 * b1;",
    "    uint cross1 = a1 * b0;",
    "    uint carry = ((low >> 16u) + (cross0 & 0xffffu) + (cross1 & 0xffffu)) >> 16u;",
    "    return a1 * b1 + (cross0 >> 16u) + (cross1 >> 16u) + carry;",
    "}",
    "uvec4 philox(uvec4 counter, uvec2 key) {",
    "    uvec4 c = counter;",
    "    uvec2 k = key;",
    "    for (int r = 0; r < 10; r++) {",
    "        if (r > 0) {",
    "            k += uvec2(0x9e3779b9u, 0xbb67ae85u);",
    "        }",
    "        uint high0 = mulHigh(0xd2511f53u, c.x);",
    "        uint low0 = 0xd2511f53u * c.x;",
    "        uint high1 = mulHigh(0xcd9e8d57u, c.z);",
    "        uint low1 = 0xcd9e8d57u * c.z;",
    "        c = uvec4(high1 ^ c.y ^ k.x, low1, high0 ^ c.w ^ k.y, low0);",
    "    }",
    "    return c;",
    "}"
].join("\n");

// One pixel per element, which computes its block (see ops/definitions/random.js): the top 24
// bits of its word, times 2^-24, which float32 holds exactly. GLSL ES 3.00 only.
export function randomUniformShader(node, target) {
    const glsl = new Glsl(target);
    const { seed, stream } = node.attrs;
    glsl.helper("philox", () => PHILOX);
    const body = [
        `uvec4 words = philox(uvec4(uint(i) / 4u, 0u, input0_at(0), 0u), uvec2(${seed}u, ${hashString(stream)}u));`,
        "float value = float(words[3 - i % 4] >> 8u) * 5.9604644775390625e-8;"
    ];
    return glsl.source({
        "inputs": [{ "count": 1, "dtype": node.inputs[0].dtype }],
        "count": sizeOf(node.output.shape),
        body,
        "results": [{ "value": "value", "dtype": node.output.dtype }]
    });
}
