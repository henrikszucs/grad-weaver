// Vulkan cases: the subgroup matrices of the WGSL compiler (src/backend/vulkan/wgsl/matrices.js),
// SPIR-V's cooperative matrices, on a device opened with them (its target's cooperativeMatrix and
// bfloat16Matrix): products of float16 and of bfloat16 (held as u16) into float32 sums, of several
// tiles, loaded from buffers and from workgroup memory (of 16-byte lines too, which "cuda" loads by
// ldmatrix), row- and column-major, stored row- and column-major, with
// subgroupMatrixMultiplyAccumulate and subgroupMatrixMultiply, each exact against the host's sums
// (the values are multiples of 1/8, their sums exact in float32); and the kernel of matmul and
// matmulTransposed on them (src/backend/vulkan/kernels/matrix-product.js), of sizes that are not
// multiples of its tiles or of 8, batched, either operand transposed, as the interpreter within a
// rounding of the dtype; and the compiler's subgroupShuffleXor and subgroupBarrier, which the kernels
// on them use. Skipped where the device has no such matrices. Run in Node by
// tests/vulkan/vulkan-matrices.test.js, and on "cuda", whose writer of PTX makes them mma.sync, by
// tests/cuda/cuda-matrices.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { compileWgsl } from "../../../src/backend/vulkan/wgsl/index.js";
import { caseList, compare, gpuBackend, newGraph, same, skipCase } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

// The tile of every product here: 16 x 16 x 16, which the matrix units of NVIDIA's GPUs (and AMD's
// and Intel's) take for 16-bit floats into f32.
const TILE = 16;

// Values from a seed: multiples of 1/8 in [-2, 2], exact in float16 and bfloat16.
const values = (count, seed) => Array.from({ "length": count }, (_, k) => (((k * 7 + seed * 13) % 33) - 16) / 8);

// The bits of a float16 or bfloat16 that holds `value` exactly (a normal number or 0).
const bitsOf = {
    "f16": (value) => {
        const bits = new Uint32Array(new Float32Array([value]).buffer)[0];
        const exponent = (bits >>> 23) & 0xff;
        return exponent === 0 ? (bits >>> 16) & 0x8000 : ((bits >>> 16) & 0x8000) | ((exponent - 112) << 10) | ((bits >>> 13) & 0x3ff);
    },
    "bf16": (value) => new Uint32Array(new Float32Array([value]).buffer)[0] >>> 16
};

// 16-bit words as the u32s that hold them in pairs, for a buffer (device.write of "uint32").
const packed = (words) => Uint32Array.from({ "length": Math.ceil(words.length / 2) }, (_, k) => (words[2 * k] | ((words[2 * k + 1] ?? 0) << 16)) >>> 0);

// The values of `matrix`, `rows` x `columns` row-major, as `layout` ("row" or "column") lays them out.
const laidOut = (matrix, rows, columns, layout) => (layout === "row" ? matrix : Array.from({ "length": rows * columns }, (_, k) => matrix[(k % rows) * columns + Math.floor(k / rows)]));

// a (M x K) x b (K x N), row-major.
const product = (a, b, M, K, N) => Array.from({ "length": M * N }, (_, k) => {
    let sum = 0;
    for (let i = 0; i < K; i++) {
        sum += a[Math.floor(k / N) * K + i] * b[i * N + (k % N)];
    }
    return sum;
});

/**
 * Runs `body` in one workgroup of a subgroup on a device with matrices of `type` ("f16" or
 * "bf16"): buffers a and b of 16-bit words (`a`, `b`), and c of `count` f32s. Resolves to c.
 */
async function runMatrices(device, { type, body, a, b, count, helpers = "" }) {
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
    const inputs = [packed(a.map(bitsOf[type])), packed(b.map(bitsOf[type]))];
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

// On a device of the backend the runner names, opened with its matrices of `type`.
const withMatrices = (type, run) => onResource({ "backend": gpuBackend.name, "options": {} }, (resource) => {
    const { device } = getResource(resource);
    const flag = type === "f16" ? "cooperativeMatrix" : "bfloat16Matrix";
    if (!device.target[flag]) {
        skipCase(`${device.name} has no cooperative matrices of ${type === "f16" ? "float16" : "bfloat16"} (${flag})`);
    }
    return run(device);
});

for (const type of ["f16", "bf16"]) {
    const matrix = (use, rows, columns) => `subgroup_matrix_${use}<${type}, ${columns}, ${rows}>`;

    add(`${type}: a product of 32 x 48 by 48 x 32 in tiles of 16, loaded from buffers row- and column-major, stored row- and column-major, is the host's`, () => withMatrices(type, async (device) => {
        const [M, K, N] = [32, 48, 32];
        const [a, b] = [values(M * K, 1), values(K * N, 2)];
        // a row-major; b column-major (its columns K apart); c row-major in its first M x N, and
        // column-major after it.
        const body = [
            `    for (var i = 0u; i < ${M / TILE}u; i++) {`,
            `        for (var j = 0u; j < ${N / TILE}u; j++) {`,
            `            var sum = subgroup_matrix_result<f32, ${TILE}, ${TILE}>(0.0);`,
            `            for (var k = 0u; k < ${K / TILE}u; k++) {`,
            `                let left = subgroupMatrixLoad<${matrix("left", TILE, TILE)}>(&a, i * ${TILE * K}u + k * ${TILE}u, false, ${K}u);`,
            `                let right = subgroupMatrixLoad<${matrix("right", TILE, TILE)}>(&b, j * ${TILE * K}u + k * ${TILE}u, true, ${K}u);`,
            "                sum = subgroupMatrixMultiplyAccumulate(left, right, sum);",
            "            }",
            `            subgroupMatrixStore(&c, i * ${TILE * N}u + j * ${TILE}u, sum, false, ${N}u);`,
            `            subgroupMatrixStore(&c, ${M * N}u + j * ${TILE * M}u + i * ${TILE}u, sum, true, ${M}u);`,
            "        }",
            "    }"
        ].join("\n");
        const c = await runMatrices(device, { type, body, a, "b": laidOut(b, K, N, "column"), "count": 2 * M * N });
        const expected = product(a, b, M, K, N);
        same(c.slice(0, M * N), expected, "row-major");
        same(c.slice(M * N), laidOut(expected, M, N, "column"), "column-major");
    }));

    add(`${type}: tiles staged in workgroup memory, and subgroupMatrixMultiply, are the host's`, () => withMatrices(type, async (device) => {
        const [a, b] = [values(TILE * TILE, 3), values(TILE * TILE, 4)];
        const storage = type === "f16" ? "f16" : "u16";
        const lanes = device.target.subgroupSize;
        const helpers = `var<workgroup> tileA: array<${storage}, ${TILE * TILE}>;\nvar<workgroup> tileB: array<${storage}, ${TILE * TILE}>;`;
        const body = [
            `    for (var e = lane; e < ${TILE * TILE}u; e += ${lanes}u) {`,
            "        tileA[e] = a[e];",
            "        tileB[e] = b[e];",
            "    }",
            "    workgroupBarrier();",
            `    let left = subgroupMatrixLoad<${matrix("left", TILE, TILE)}>(&tileA, 0u, false, ${TILE}u);`,
            `    let right = subgroupMatrixLoad<${matrix("right", TILE, TILE)}>(&tileB, 0u, false, ${TILE}u);`,
            `    let sum = subgroupMatrixMultiply<subgroup_matrix_result<f32, ${TILE}, ${TILE}> >(left, right);`,
            `    subgroupMatrixStore(&c, 0u, sum, false, ${TILE}u);`
        ].join("\n");
        const c = await runMatrices(device, { type, body, a, b, "count": TILE * TILE, helpers });
        same(c, product(a, b, TILE, TILE, TILE), "from workgroup memory");
    }));

    add(`${type}: tiles in workgroup memory of 16-byte rows, row- and column-major (ldmatrix on "cuda", transposed or not), are the host's`, () => withMatrices(type, async (device) => {
        const [a, b] = [values(TILE * TILE, 5), values(TILE * TILE, 6)];
        // A row-major, A column-major, B row-major and B column-major in workgroup memory, one after
        // the other, in vec4<u32>s of 8 values, their lines 3 vec4s apart (one of padding).
        const lanes = device.target.subgroupSize;
        const storage = type === "f16" ? "f16" : "u16";
        const helpers = [`var<workgroup> tiles: array<vec4<u32>, ${4 * TILE * 3}>;`, `var<workgroup> words: array<${storage}, ${4 * TILE * 24}>;`];
        const body = [
            // Each value goes to its place in a row-major and a column-major copy, as 16-bit words.
            `    for (var e = lane; e < ${TILE * TILE}u; e += ${lanes}u) {`,
            `        let row = e / ${TILE}u;`,
            `        let column = e % ${TILE}u;`,
            "        words[row * 24u + column] = a[e];",
            `        words[${TILE * 24}u + column * 24u + row] = a[e];`,
            `        words[${2 * TILE * 24}u + row * 24u + column] = b[e];`,
            `        words[${3 * TILE * 24}u + column * 24u + row] = b[e];`,
            "    }",
            "    workgroupBarrier();",
            `    for (var e = lane; e < ${4 * TILE * 3}u; e += ${lanes}u) {`,
            "        tiles[e] = vec4<u32>(pack(e * 8u), pack(e * 8u + 2u), pack(e * 8u + 4u), pack(e * 8u + 6u));",
            "    }",
            "    workgroupBarrier();",
            `    var sum = subgroup_matrix_result<f32, ${TILE}, ${TILE}>(0.0);`,
            `    let rowsA = subgroupMatrixLoad<${matrix("left", TILE, TILE)}>(&tiles, 0u, false, 3u);`,
            `    let columnsB = subgroupMatrixLoad<${matrix("right", TILE, TILE)}>(&tiles, ${3 * TILE * 3}u, true, 3u);`,
            `    let columnsA = subgroupMatrixLoad<${matrix("left", TILE, TILE)}>(&tiles, ${TILE * 3}u, true, 3u);`,
            `    let rowsB = subgroupMatrixLoad<${matrix("right", TILE, TILE)}>(&tiles, ${2 * TILE * 3}u, false, 3u);`,
            "    subgroupMatrixStore(&c, 0u, subgroupMatrixMultiplyAccumulate(rowsA, columnsB, sum), false, 16u);",
            `    subgroupMatrixStore(&c, ${TILE * TILE}u, subgroupMatrixMultiplyAccumulate(columnsA, rowsB, sum), false, 16u);`
        ].join("\n");
        const bitsOfWord = type === "f16" ? "bitcast<u32>(vec2<f16>(words[at], words[at + 1u]))" : "u32(words[at]) | (u32(words[at + 1u]) << 16u)";
        const pack = `fn pack(at: u32) -> u32 { return ${bitsOfWord}; }`;
        const c = await runMatrices(device, { type, body, a, b, "count": 2 * TILE * TILE, "helpers": [...helpers, pack].join("\n") });
        const expected = product(a, b, TILE, TILE, TILE);
        same(c.slice(0, TILE * TILE), expected, "A row-major, B column-major");
        same(c.slice(TILE * TILE), expected, "A column-major, B row-major");
    }));
}

for (const [dtype, type] of [["bfloat16", "bf16"], ["float16", "f16"]]) {
    add(`matmul of ${dtype} on the matrix units, of sizes not of its tiles and batched (B shared and not), agrees with the interpreter`, () => withMatrices(type, async (device) => {
        const { graph, ops } = newGraph();
        // Rows of a multiple of 8 values, read 8 at a time, and others (41, 130, 25), read one by one;
        // the results written 8 at a time where their rows are of a multiple of 8, else one by one,
        // and of a split sum (few tiles, a long sum) both ways too.
        const shapes = [[[100, 40], [40, 136]], [[3, 70, 24], [24, 40]], [[2, 70, 24], [2, 24, 40]], [[200, 1000], [1000, 264]], [[100, 41], [41, 130]], [[2, 70, 25], [2, 25, 41]], [[64, 1000], [1000, 130]]];
        const feeds = {};
        const fetches = shapes.map(([a, b], k) => {
            feeds[`a${k}`] = [values(a.reduce((x, y) => x * y), 5 + k), a, dtype];
            feeds[`b${k}`] = [values(b.reduce((x, y) => x * y), 9 + k), b, dtype];
            return ops.matmul(ops.input(`a${k}`, a, dtype), ops.input(`b${k}`, b, dtype));
        });
        // Its sums are f32's, the interpreter's float64's: within a rounding of the dtype.
        await compare(device, graph, { fetches }, feeds, { "backend": gpuBackend.name, "tolerance": dtype === "bfloat16" ? 2 ** -8 : 2 ** -11, "kernels": { "matmul": `${gpuBackend.name}.matmul.${dtype}Matrices` } });
    }));
}

for (const dtype of ["bfloat16", "float16"]) {
    add(`matmulTransposed of ${dtype} on the matrix units: either operand transposed, both, batched, and a long sum, agrees with the interpreter`, () => withMatrices(dtype === "bfloat16" ? "bf16" : "f16", async (device) => {
        const { graph, ops } = newGraph();
        // [a's shape, b's shape, axesA, axesB]: rows in memory of a multiple of 8 values, and not.
        const cases = [
            [[41, 100], [41, 130], [1, 0], null],
            [[64, 1001], [64, 1001], [1, 0], null],
            [[2, 70, 25], [2, 41, 25], null, [0, 2, 1]],
            [[40, 104], [40, 136], [1, 0], null],
            [[100, 40], [136, 40], null, [1, 0]],
            [[40, 104], [136, 40], [1, 0], [1, 0]],
            [[2, 24, 72], [2, 24, 40], [0, 2, 1], null],
            [[2, 70, 24], [2, 40, 24], null, [0, 2, 1]],
            [[64, 1000], [264, 1000], null, [1, 0]]
        ];
        const feeds = {};
        const fetches = cases.map(([a, b, axesA, axesB], k) => {
            feeds[`a${k}`] = [values(a.reduce((x, y) => x * y), 3 + k), a, dtype];
            feeds[`b${k}`] = [values(b.reduce((x, y) => x * y), 7 + k), b, dtype];
            return ops.matmulTransposed(ops.input(`a${k}`, a, dtype), ops.input(`b${k}`, b, dtype), axesA, axesB);
        });
        await compare(device, graph, { fetches }, feeds, { "backend": gpuBackend.name, "tolerance": dtype === "bfloat16" ? 2 ** -8 : 2 ** -11, "kernels": { "matmulTransposed": `${gpuBackend.name}.matmulTransposed.${dtype}Matrices` } });
    }));
}

add("subgroupShuffleXor takes the other invocation's value, and subgroupBarrier orders the subgroup's workgroup memory", () => withMatrices("f16", async (device) => {
    const source = [
        "@group(0) @binding(0) var<storage, read_write> c: array<f32>;",
        "var<workgroup> shared: array<f32, 128>;",
        "@compute @workgroup_size(128)",
        "fn main(@builtin(local_invocation_index) lane: u32) {",
        "    c[lane] = subgroupShuffleXor(f32(lane), 1u) + subgroupShuffleXor(f32(lane) * 100.0, 6u);",
        "    shared[lane] = f32(lane) * 2.0;",
        "    subgroupBarrier();",
        "    c[128u + lane] = shared[lane ^ 1u];",
        "}"
    ].join("\n");
    const pipeline = device.pipeline(compileWgsl(source, device.target).words);
    const buffer = device.allocate(256 * 4);
    device.dispatch(pipeline, new Uint8Array(BigUint64Array.from([buffer.address]).buffer), [1, 1, 1]);
    const read = device.read(buffer, "float32", 256);
    await device.submit();
    const c = Array.from(await read);
    device.free(buffer);
    const lanes = Array.from({ "length": 128 }, (_, lane) => lane);
    same(c.slice(0, 128), lanes.map((lane) => (lane ^ 1) + 100 * (lane ^ 6)), "shuffles");
    same(c.slice(128), lanes.map((lane) => 2 * (lane ^ 1)), "through workgroup memory");
}));
