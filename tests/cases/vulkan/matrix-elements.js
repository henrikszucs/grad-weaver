// Vulkan cases: work on each element of a subgroup matrix, the WGSL compiler's own
// subgroupMatrixElementwise and subgroupMatrixConvert (src/backend/vulkan/wgsl/matrices.js, after
// SPV_NV_cooperative_matrix2; on "cuda" the registers of the tensor cores' fragments,
// src/backend/cuda/ptx/matrix-elements.js), on a device opened with them (its target's
// matrixElements): a function of each element's row and column, of another matrix's element at the
// same place and of a scalar, and sums converted to a left matrix of float16 or bfloat16, rounded
// to nearest, then multiplied, and rows reduced (subgroupMatrixRowReduce: their largest, their
// sums): each exact against the host. Skipped where the device has no such
// work. Run in Node by tests/vulkan/vulkan-matrix-elements.test.js, and on "cuda" by
// tests/cuda/cuda-matrix-elements.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { caseList, gpuBackend, same, skipCase } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

const TILE = 16;
const AREA = TILE * TILE;

// Values from a seed: multiples of 1/8 in [-2, 2], exact in float16 and bfloat16.
const values = (count, seed) => Array.from({ "length": count }, (_, k) => (((k * 7 + seed * 13) % 33) - 16) / 8);
const identity = Array.from({ "length": AREA }, (_, k) => (Math.floor(k / TILE) === k % TILE ? 1 : 0));

// A float32 rounded to nearest (ties to even) in a 16-bit float, as a number; and its bits.
const bf16Bits = (value) => {
    const bits = new Uint32Array(new Float32Array([value]).buffer)[0];
    return ((bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16) & 0xffff;
};
const ROUND = {
    "f16": (value) => new Float16Array([value])[0],
    "bf16": (value) => new Float32Array(new Uint32Array([bf16Bits(value) << 16]).buffer)[0]
};
const BITS = {
    "f16": (value) => new Uint16Array(new Float16Array([value]).buffer)[0],
    "bf16": bf16Bits
};
const packed = (words) => Uint32Array.from({ "length": Math.ceil(words.length / 2) }, (_, k) => (words[2 * k] | ((words[2 * k + 1] ?? 0) << 16)) >>> 0);

// Runs `body` in one subgroup: buffers a and b of 16-bit values, c of `count` f32s. Resolves to c.
async function run(device, { type, helpers, body, a, b, count }) {
    const storage = type === "f16" ? "f16" : "u16";
    const source = [
        `@group(0) @binding(0) var<storage, read> a: array<${storage}>;`,
        `@group(0) @binding(1) var<storage, read> b: array<${storage}>;`,
        "@group(0) @binding(2) var<storage, read_write> c: array<f32>;",
        helpers,
        `@compute @workgroup_size(${device.target.subgroupSize})`,
        "fn main(@builtin(local_invocation_index) lane: u32) {",
        body,
        "}"
    ].join("\n");
    const pipeline = device.pipeline(compileWgsl(source, device.target).words);
    const inputs = [packed(a.map(BITS[type])), packed(b.map(BITS[type]))];
    const buffers = [...inputs.map((array) => array.byteLength), count * 4].map((bytes) => device.allocate(bytes));
    inputs.forEach((array, k) => device.write(buffers[k], array, "uint32"));
    device.write(buffers[2], new Float32Array(count), "float32");
    device.dispatch(pipeline, new Uint8Array(BigUint64Array.from(buffers, (buffer) => buffer.address).buffer), [1, 1, 1]);
    const read = device.read(buffers[2], "float32", count);
    await device.submit();
    const result = Array.from(await read);
    buffers.forEach((buffer) => device.free(buffer));
    return result;
}

for (const type of ["f16", "bf16"]) {
    add(`${type}: a function of each element of a matrix of sums, its row and column, another matrix's element and a scalar; the sums made a left matrix, rounded to nearest, and multiplied; rows reduced, as the host`, () => onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
        const { device } = getResource(resource);
        const flag = type === "f16" ? "cooperativeMatrix" : "bfloat16Matrix";
        if (!device.target.matrixElements || !device.target[flag]) {
            skipCase(`${device.name} has no work on the elements of matrices of ${type} (matrixElements, ${flag})`);
        }
        const [A, B] = [values(AREA, 1), values(AREA, 2)];
        const result = `subgroup_matrix_result<f32, ${TILE}, ${TILE}>`;
        const left = `subgroup_matrix_left<${type}, ${TILE}, ${TILE}>`;
        const right = `subgroup_matrix_right<${type}, ${TILE}, ${TILE}>`;
        const helpers = [
            "fn place(row: u32, column: u32, value: f32) -> f32 { return value + f32(row * 16u + column) * 4096.0; }",
            "fn masked(row: u32, column: u32, value: f32, other: f32, by: f32) -> f32 { return select(-value, value + other * by, row <= column); }",
            "fn fine(row: u32, column: u32, value: f32) -> f32 { return value + f32(column + 1u) / 1024.0 + f32(row) / 8.0; }",
            "fn larger(a: f32, b: f32) -> f32 { return max(a, b); }",
            "fn plus(a: f32, b: f32) -> f32 { return a + b; }"
        ].join("\n");
        // A and the identity in a, B in b: s = A x I and o = B x I are A and B in sums.
        const body = [
            `    let one = subgroupMatrixLoad<${right}>(&a, ${AREA}u, false, ${TILE}u);`,
            `    let s = subgroupMatrixMultiply<${result}>(subgroupMatrixLoad<${left}>(&a, 0u, false, ${TILE}u), one);`,
            `    let o = subgroupMatrixMultiply<${result}>(subgroupMatrixLoad<${left}>(&b, 0u, false, ${TILE}u), one);`,
            `    subgroupMatrixStore(&c, 0u, subgroupMatrixElementwise(s, place), false, ${TILE}u);`,
            "    let m = subgroupMatrixElementwise(s, masked, o, 0.5);",
            `    subgroupMatrixStore(&c, ${AREA}u, subgroupMatrixMultiply<${result}>(subgroupMatrixConvert<${left}>(m), one), false, ${TILE}u);`,
            `    let f = subgroupMatrixConvert<${left}>(subgroupMatrixElementwise(s, fine));`,
            `    subgroupMatrixStore(&c, ${2 * AREA}u, subgroupMatrixMultiply<${result}>(f, one), false, ${TILE}u);`,
            `    subgroupMatrixStore(&c, ${3 * AREA}u, subgroupMatrixRowReduce(s, larger), false, ${TILE}u);`,
            `    subgroupMatrixStore(&c, ${4 * AREA}u, subgroupMatrixRowReduce(s, plus), false, ${TILE}u);`
        ].join("\n");
        const c = await run(device, { type, helpers, body, "a": [...A, ...identity], "b": B, "count": 5 * AREA });
        const at = (k) => [Math.floor(k / TILE), k % TILE];
        same(c.slice(0, AREA), A.map((value, k) => value + (at(k)[0] * TILE + at(k)[1]) * 4096), "each element given its row and column");
        same(c.slice(AREA, 2 * AREA), A.map((value, k) => (at(k)[0] <= at(k)[1] ? value + B[k] * 0.5 : -value)), "another matrix's element and a scalar, converted and multiplied by the identity");
        same(c.slice(2 * AREA, 3 * AREA), A.map((value, k) => ROUND[type](Math.fround(value + (at(k)[1] + 1) / 1024 + at(k)[0] / 8))), `values rounded to nearest in ${type}`);
        const rowOf = (k) => A.slice(at(k)[0] * TILE, (at(k)[0] + 1) * TILE);
        same(c.slice(3 * AREA, 4 * AREA), A.map((_, k) => Math.max(...rowOf(k))), "each element its row's largest");
        same(c.slice(4 * AREA), A.map((_, k) => rowOf(k).reduce((sum, value) => sum + value, 0)), "each element its row's sum");
    }));
}
