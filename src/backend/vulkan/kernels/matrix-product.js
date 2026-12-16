// matmul of bfloat16 or float16 matrices on the GPU's matrix units: the subgroup matrices of the
// WGSL compiler (../wgsl/matrices.js), SPIR-V's cooperative matrices, on a device opened with them
// (its target's bfloat16Matrix or cooperativeMatrix). Products of 16-bit floats are exact in f32,
// and the sums are f32's, as the tiled kernel's are: only their order differs.
//
// A workgroup of 4 subgroups takes a tile of 64 x 128 results, a subgroup 32 x 64 of them (2 x 4
// matrices of 16 x 16 sums). Along the sum, tiles of 32 of A's columns and B's rows are copied into
// workgroup memory, two stages of it: each invocation loads its share of the next tile (16 bytes a
// load, 8 values) while the subgroups multiply the current one, and stores it into the other stage
// after, one barrier a tile. A row of a tile in workgroup memory is padded by 16 bytes, which keeps
// the matrix units' reads of 8 rows from sharing banks (unpadded, 4096³ took 2.15 ms, not 1.94).
// Measured on the RTX 3090 (2026-12-16), a product of 4,096³ bfloat16 values took 1.91 ms, 72
// TFLOPS (torch.matmul: 2.17 ms, 63 TFLOPS; tiles of 128 x 128, 4 subgroups of 64 x 64: 71; of 8
// subgroups of 64 x 32: 67; 64 columns of the sum a tile: 64).
//
// The sums are stored a matrix at a time into workgroup memory, from which each invocation rounds 8
// of them to the result's dtype and writes those inside the result. Rows past M and columns past N
// are loaded as zeros, so any M is taken; K and N must be multiples of 8, the values of a load.

import { productLayout } from "../../../ops/definitions/linalg.js";
import { shaderFor } from "../../webgpu/wgsl/index.js";
import { layoutOf } from "../dtypes.js";

const T = 16;
const [BM, BN, BK] = [64, 128, 32];
const [WM, WN] = [32, 64];
const SUBGROUP = 32;
const WARPS = (BM / WM) * (BN / WN);
const LANES = WARPS * SUBGROUP;
// The rows of a tile in workgroup memory, in vec4<u32>s of 8 values, padded by one.
const SA = BK / 8 + 1;
const SB = BN / 8 + 1;
// An invocation's loads of a stage, of A's tile and of B's.
const LOADS = { "a": (BM * BK) / 8 / LANES, "b": (BK * BN) / 8 / LANES };

const MAX_WORKGROUPS = 65535;

// The product's sizes: `count` products of [M, K] and [K, N], B's one for all unless batched.
function sizesOf(node) {
    const [a, b] = node.inputs;
    const { count, rows, inner, columns, batched } = productLayout(a.shape, b.shape);
    return { count, batched, "M": rows, "K": inner, "N": columns };
}

/**
 * Whether the kernel takes a matmul node on `device` (see the file's comment): one whose 16-bit
 * floats the device holds in 16 bits (bfloat16 needs 16-bit integers, its storage).
 */
export function matricesTake(node, device) {
    const { count, M, K, N } = sizesOf(node);
    return device.target.subgroupSize === SUBGROUP && layoutOf(node.output.dtype, device.target)?.bytes === 2 && K % 8 === 0 && N % 8 === 0 && K > 0 && M > 0
        && count <= MAX_WORKGROUPS && Math.ceil(M / BM) <= MAX_WORKGROUPS && Math.ceil(N / BN) <= MAX_WORKGROUPS;
}

// Where an invocation's vec4s of a stage come from (`at`, without the stage's offset along the
// sum) and go in workgroup memory (`to`): its rows and columns in the tiles.
function placesOf({ M, K, N }) {
    const lines = [];
    for (let l = 0; l < LOADS.a; l++) {
        lines.push(
            `    let aRow${l} = (lane + ${l * LANES}u) / ${BK / 8}u;`,
            `    let aColumn${l} = (lane + ${l * LANES}u) % ${BK / 8}u;`,
            `    let aAt${l} = aBase + (row0 + aRow${l}) * ${K / 8}u + aColumn${l};`,
            `    let aTo${l} = aRow${l} * ${SA}u + aColumn${l};`
        );
    }
    for (let l = 0; l < LOADS.b; l++) {
        lines.push(
            `    let bRow${l} = (lane + ${l * LANES}u) / ${BN / 8}u;`,
            `    let bColumn${l} = (lane + ${l * LANES}u) % ${BN / 8}u;`,
            `    let bAt${l} = bBase + bRow${l} * ${N / 8}u + col0 / 8u + bColumn${l};`,
            `    let bTo${l} = bRow${l} * ${SB}u + bColumn${l};`
        );
    }
    return lines;
}

// The lines that load an invocation's share of the tiles at `k` along the sum into registers
// (`prefix` a and b): zeros outside the matrices.
function loadLines({ M, K, N }, k, prefix) {
    const load = (name, l, inside, at) => [`    var ${prefix}${name.toUpperCase()}${l} = vec4<u32>(0u);`, `    if (${inside}) { ${prefix}${name.toUpperCase()}${l} = input${name === "a" ? 0 : 1}[${at}]; }`];
    return [
        ...Array.from({ "length": LOADS.a }, (_, l) => load("a", l, `row0 + aRow${l} < ${M}u && ${k} + aColumn${l} * 8u < ${K}u`, `aAt${l} + (${k}) / 8u`)),
        ...Array.from({ "length": LOADS.b }, (_, l) => load("b", l, `${k} + bRow${l} < ${K}u && col0 + bColumn${l} * 8u < ${N}u`, `bAt${l} + (${k}) * ${N / 8}u`))
    ].flat();
}

// The lines that store the registers (`prefix`) into the stage at `a` and `b` of workgroup memory.
const storeLines = (prefix, a, b) => [
    ...Array.from({ "length": LOADS.a }, (_, l) => `    tileA[${a}aTo${l}] = ${prefix}A${l};`),
    ...Array.from({ "length": LOADS.b }, (_, l) => `    tileB[${b}bTo${l}] = ${prefix}B${l};`)
];

// The lines that multiply the stage's tiles into the sums: a subgroup's 2 x 4 matrices, for each
// 16 of the tile's 32 along the sum.
function multiplyLines(type) {
    const lines = [];
    for (let kk = 0; kk < BK / T; kk++) {
        for (let i = 0; i < WM / T; i++) {
            lines.push(`    let a${kk}_${i} = subgroupMatrixLoad<subgroup_matrix_left<${type}, ${T}, ${T}> >(&tileA, fromA + ${i * T * SA + (kk * T) / 8}u, false, ${SA}u);`);
        }
        for (let j = 0; j < WN / T; j++) {
            lines.push(`    let b${kk}_${j} = subgroupMatrixLoad<subgroup_matrix_right<${type}, ${T}, ${T}> >(&tileB, fromB + ${kk * T * SB + (j * T) / 8}u, false, ${SB}u);`);
        }
        for (let i = 0; i < WM / T; i++) {
            for (let j = 0; j < WN / T; j++) {
                lines.push(`    sum${i}_${j} = subgroupMatrixMultiplyAccumulate(a${kk}_${i}, b${kk}_${j}, sum${i}_${j});`);
            }
        }
    }
    return lines;
}

/** The shader of a matmul node of 16-bit floats (see the file's comment). */
export function matrixProductShader(node, target) {
    const shader = shaderFor(target);
    const { dtype } = node.output;
    const sizes = sizesOf(node);
    const { count, batched, M, K, N } = sizes;
    const indent = (lines) => lines.map((line) => `    ${line}`);
    const sums = [];
    for (let i = 0; i < WM / T; i++) {
        for (let j = 0; j < WN / T; j++) {
            sums.push([i, j]);
        }
    }
    // A matrix of sums through workgroup memory, rounded to the result's dtype.
    const written = ([i, j]) => [
        `    subgroupMatrixStore(&sums, mine, sum${i}_${j}, false, ${T}u);`,
        "    workgroupBarrier();",
        `    for (var e = lane % ${SUBGROUP}u; e < ${T * T}u; e += ${SUBGROUP}u) {`,
        `        let row = row0 + warpRow + ${i * T}u + e / ${T}u;`,
        `        let column = col0 + warpCol + ${j * T}u + e % ${T}u;`,
        `        if (row < ${M}u && column < ${N}u) {`,
        `            output0[cBase + row * ${N}u + column] = ${shader.store(shader.round("sums[mine + e]", dtype), dtype)};`,
        "        }",
        "    }",
        "    workgroupBarrier();"
    ];
    const lines = [
        "@group(0) @binding(0) var<storage, read> input0: array<vec4<u32>>;",
        "@group(0) @binding(1) var<storage, read> input1: array<vec4<u32>>;",
        `@group(0) @binding(2) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`,
        "",
        `var<workgroup> tileA: array<vec4<u32>, ${2 * BM * SA}>;`,
        `var<workgroup> tileB: array<vec4<u32>, ${2 * BK * SB}>;`,
        `var<workgroup> sums: array<f32, ${WARPS * T * T}>;`,
        "",
        `@compute @workgroup_size(${LANES})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {",
        `    let row0 = group.y * ${BM}u;`,
        `    let col0 = group.x * ${BN}u;`,
        `    let aBase = group.z * ${(M * K) / 8}u;`,
        `    let bBase = ${batched ? `group.z * ${(K * N) / 8}u` : "0u"};`,
        `    let cBase = group.z * ${M * N}u;`,
        `    let warp = lane / ${SUBGROUP}u;`,
        `    let warpRow = (warp / ${BN / WN}u) * ${WM}u;`,
        `    let warpCol = (warp % ${BN / WN}u) * ${WN}u;`,
        `    let mine = warp * ${T * T}u;`,
        ...placesOf(sizes),
        ...sums.map(([i, j]) => `    var sum${i}_${j} = subgroup_matrix_result<f32, ${T}, ${T}>(0.0);`),
        // The first stage, then a tile along the sum an iteration.
        ...loadLines(sizes, "0u", "first"),
        ...storeLines("first", "", ""),
        "    workgroupBarrier();",
        `    for (var k = 0u; k < ${K}u; k += ${BK}u) {`,
        `        let stage = (k / ${BK}u) % 2u;`,
        ...indent(loadLines(sizes, `k + ${BK}u`, "next")),
        `        let fromA = stage * ${BM * SA}u + warpRow * ${SA}u;`,
        `        let fromB = stage * ${BK * SB}u + warpCol / 8u;`,
        ...indent(multiplyLines(dtype === "bfloat16" ? "bf16" : "f16")),
        `        let toA = (1u - stage) * ${BM * SA}u;`,
        `        let toB = (1u - stage) * ${BK * SB}u;`,
        ...indent(storeLines("next", "toA + ", "toB + ")),
        "        workgroupBarrier();",
        "    }",
        ...sums.flatMap(written),
        "}"
    ];
    return { "source": shader.source(lines), "workgroups": [Math.ceil(N / BN), Math.ceil(M / BM), count], "count": count * M * N };
}
