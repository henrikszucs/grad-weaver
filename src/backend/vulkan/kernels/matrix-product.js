// matmul and matmulTransposed of bfloat16 or float16 matrices on the GPU's matrix units: the
// subgroup matrices of the WGSL compiler (../wgsl/matrices.js), SPIR-V's cooperative matrices, on a
// device opened with them (its target's bfloat16Matrix or cooperativeMatrix). Products of 16-bit
// floats are exact in f32, and the sums are f32's, as the tiled kernel's are: only their order
// differs.
//
// A workgroup of 4 subgroups takes a tile of 64 x 128 results, a subgroup 32 x 64 of them (2 x 4
// matrices of 16 x 16 sums). Along the sum, tiles of 32 are copied into workgroup memory, two
// stages of it: each invocation loads its share of the next tiles (16 bytes a load, 8 values)
// while the subgroups multiply the current ones, and stores it into the other stage after, one
// barrier a tile. A tile is copied as its operand lies in memory, its lines (an operand's rows)
// padded by 16 bytes, which keeps the matrix units' reads of 8 lines from sharing banks (unpadded,
// 4096³ took 2.15 ms, not 1.94): a transposed operand of matmulTransposed (its matrices' two axes
// swapped) is read column-major from it. Measured on the RTX 3090 (2026-12-16, scratch kernels), a
// product of 4,096³ bfloat16 values took 1.91 ms, 72 TFLOPS (torch.matmul: 63 to 70); tiles of 128
// x 128 with subgroups of 64 x 64: 71; 8 subgroups of 64 x 32: 67; tiles of 64 along the sum: 64.
//
// Workgroups go along the smaller operand first, so that the larger is read once (L2 keeps the
// smaller). The sums are stored a matrix at a time into workgroup memory, from which each invocation rounds 8
// of them to the result's dtype and writes those inside the result. Lines and values past the
// matrices are loaded as zeros, so any sizes are taken. An operand whose rows in memory are not of
// a multiple of 8 values (GPT-2's 50,257 scores a row) is loaded a value at a time, its 8 values
// packed into a vec4 as they go into workgroup memory: its rows' starts are not 16-byte aligned.

import { productLayout } from "../../../ops/definitions/linalg.js";
import { transposeAxes } from "../../../ops/definitions/shape.js";
import { shaderFor } from "../../webgpu/wgsl/index.js";
import { layoutOf } from "../dtypes.js";

const T = 16;
const [BM, BN, BK] = [64, 128, 32];
const [WM, WN] = [32, 64];
const SUBGROUP = 32;
const WARPS = (BM / WM) * (BN / WN);
const LANES = WARPS * SUBGROUP;
const MAX_WORKGROUPS = 65535;

// Whether `axes` (null: none) transposes a stored operand of `rank` dimensions as a product reads
// it: true where it swaps its matrices' two axes, false for none, null for another order.
function swapOf(axes, rank) {
    const order = axes === null || axes === undefined ? null : transposeAxes(axes, rank);
    if (order === null || order.every((axis, index) => axis === index)) {
        return false;
    }
    const leading = order.slice(0, -2).every((axis, index) => axis === index);
    return leading && order.at(-2) === rank - 1 && order.at(-1) === rank - 2 ? true : null;
}

// The product's sizes: `count` products of [M, K] and [K, N], B's one for all unless batched, and
// whether each operand is stored transposed (null: in an order the kernel does not read; a batch
// of A's transposed matrices times one B, whose rows would be taken as one matrix, too).
function sizesOf(node) {
    const [a, b] = node.inputs;
    const transposedRows = swapOf(node.attrs.axesA, a.shape.length) === true && a.shape.length > 2 && b.shape.length === 2;
    const [aT, bT] = [transposedRows ? null : swapOf(node.attrs.axesA, a.shape.length), swapOf(node.attrs.axesB, b.shape.length)];
    const read = (shape, swapped) => (swapped ? [...shape.slice(0, -2), shape.at(-1), shape.at(-2)] : shape);
    const { count, rows, inner, columns, batched } = productLayout(read(a.shape, aT), read(b.shape, bT));
    return { count, batched, "M": rows, "K": inner, "N": columns, aT, bT };
}

// How an operand's tiles are copied: `lines` x `values` of a tile as it lies in memory, the
// matrix's lines (`linesTotal`) and values a line (`valuesTotal`), whether the sum runs along its
// lines (`kLines`), where a tile starts across the sum (`start`, of the workgroup), the vec4s of a
// line in workgroup memory (`stride`, one of padding), and the values an index of its buffer
// takes (`unit`: 8, a vec4's, where its rows are aligned to them, else 1).
function operandOf(name, { M, K, N, aT, bT }) {
    // A stored as [M, K] has the sum along its lines' values; B as [K, N] along its lines.
    const [across, total, kLines] = name === "a" ? [BM, M, aT] : [BN, N, !bT];
    const [lines, values] = kLines ? [BK, across] : [across, BK];
    const valuesTotal = kLines ? total : K;
    return {
        name, lines, values, kLines, valuesTotal, "stride": values / 8 + 1, "loads": (lines * values) / 8 / LANES,
        "linesTotal": kLines ? K : total, "start": name === "a" ? "row0" : "col0", "unit": valuesTotal % 8 === 0 ? 8 : 1
    };
}

// The functions that load 8 values of an operand's buffer of 16-bit words from `at` as a vec4,
// the values from `count` on zero, for an operand whose rows are not aligned to vec4s.
function wordsOf(operand, input) {
    const value = (j) => `valueOf${input}(at, ${j}u, count)`;
    return [
        `fn valueOf${input}(at: u32, j: u32, count: u32) -> u32 { if (j < count) { return u32(input${input}[at + j]); } return 0u; }`,
        `fn vectorOf${input}(at: u32, count: u32) -> vec4<u32> {`,
        `    return vec4<u32>(${[0, 2, 4, 6].map((j) => `${value(j)} | (${value(j + 1)} << 16u)`).join(", ")});`,
        "}"
    ];
}

/**
 * Whether the kernel takes a matmul or matmulTransposed node on `device` (see the file's comment):
 * one of two operands of its result's 16-bit float, which the device holds in 16 bits (bfloat16
 * needs 16-bit integers, its storage); not a product of mixed dtypes.
 */
export function matricesTake(node, device) {
    if (node.inputs.some((input) => input.dtype !== node.output.dtype)) {
        return false;
    }
    const sizes = sizesOf(node);
    const { count, M, K, N, aT, bT } = sizes;
    // Words of 16 bits are read where an operand's rows are not aligned.
    const words = ["a", "b"].some((name) => operandOf(name, sizes).unit === 1);
    return aT !== null && bT !== null && device.target.subgroupSize === SUBGROUP && layoutOf(node.output.dtype, device.target)?.bytes === 2
        && (!words || device.target.int16) && K > 0 && M > 0 && N > 0
        && count <= MAX_WORKGROUPS && Math.ceil(M / BM) <= MAX_WORKGROUPS && Math.ceil(N / BN) <= MAX_WORKGROUPS;
}

// Where an invocation's vec4s of a stage of an operand come from (`at`, without the stage's offset
// along the sum) and go in workgroup memory (`to`): its lines and vec4s in the tile.
function placesOf(operand) {
    const { name, values, stride, valuesTotal, kLines, start, unit } = operand;
    return Array.from({ "length": operand.loads }, (_, l) => [
        `    let ${name}Line${l} = (lane + ${l * LANES}u) / ${values / 8}u;`,
        `    let ${name}Vector${l} = (lane + ${l * LANES}u) % ${values / 8}u;`,
        `    let ${name}At${l} = ${name}Base + (${kLines ? "" : `${start} + `}${name}Line${l}) * ${valuesTotal / unit}u + (${kLines ? `${start} + ` : ""}${name}Vector${l} * 8u) / ${unit}u;`,
        `    let ${name}To${l} = ${name}Line${l} * ${stride}u + ${name}Vector${l};`
    ]).flat();
}

// The lines that load an invocation's share of an operand's tile at `k` along the sum into
// registers (`prefix`): zeros outside the matrix; declared, or set where `declared` already.
function loadLines(operand, k, prefix, declared = false) {
    const { name, kLines, start, linesTotal, valuesTotal, unit } = operand;
    const register = `${prefix}${name.toUpperCase()}`;
    const input = name === "a" ? 0 : 1;
    return Array.from({ "length": operand.loads }, (_, l) => {
        const line = kLines ? `${k} + ${name}Line${l}` : `${start} + ${name}Line${l}`;
        const value = kLines ? `${start} + ${name}Vector${l} * 8u` : `${k} + ${name}Vector${l} * 8u`;
        const at = kLines ? `${name}At${l} + (${k}) * ${valuesTotal / unit}u` : `${name}At${l} + (${k}) / ${unit}u`;
        const loaded = unit === 8 ? `input${input}[${at}]` : `vectorOf${input}(${at}, min(${valuesTotal}u - (${value}), 8u))`;
        return [`    ${declared ? "" : "var "}${register}${l} = vec4<u32>(0u);`, `    if (${line} < ${linesTotal}u && ${value} < ${valuesTotal}u) { ${register}${l} = ${loaded}; }`];
    }).flat();
}

// The lines that store the registers (`prefix`) into the stage at `offset` of an operand's tile.
const storeLines = (operand, prefix, offset) => Array.from({ "length": operand.loads }, (_, l) => `    tile${operand.name.toUpperCase()}[${offset}${operand.name}To${l}] = ${prefix}${operand.name.toUpperCase()}${l};`);

// The lines that multiply the stage's tiles into the sums: a subgroup's 2 x 4 matrices, for each
// 16 of the tile's 32 along the sum. A matrix starts at its first line and vec4 in the tile.
function multiplyLines(type, a, b) {
    const at = (operand, kk, across) => (operand.kLines ? `${kk * T * operand.stride}u + (${across}) / 8u` : `(${across}) * ${operand.stride}u + ${(kk * T) / 8}u`);
    const lines = [];
    for (let kk = 0; kk < BK / T; kk++) {
        for (let i = 0; i < WM / T; i++) {
            lines.push(`    let a${kk}_${i} = subgroupMatrixLoad<subgroup_matrix_left<${type}, ${T}, ${T}> >(&tileA, fromA + ${at(a, kk, `warpRow + ${i * T}u`)}, ${a.kLines}, ${a.stride}u);`);
        }
        for (let j = 0; j < WN / T; j++) {
            lines.push(`    let b${kk}_${j} = subgroupMatrixLoad<subgroup_matrix_right<${type}, ${T}, ${T}> >(&tileB, fromB + ${at(b, kk, `warpCol + ${j * T}u`)}, ${!b.kLines}, ${b.stride}u);`);
        }
        for (let i = 0; i < WM / T; i++) {
            for (let j = 0; j < WN / T; j++) {
                lines.push(`    sum${i}_${j} = subgroupMatrixMultiplyAccumulate(a${kk}_${i}, b${kk}_${j}, sum${i}_${j});`);
            }
        }
    }
    return lines;
}

/** The shader of a matmul or matmulTransposed node of 16-bit floats (see the file's comment). */
export function matrixProductShader(node, target) {
    const shader = shaderFor(target);
    const { dtype } = node.output;
    const sizes = sizesOf(node);
    const { count, batched, M, K, N } = sizes;
    const [a, b] = [operandOf("a", sizes), operandOf("b", sizes)];
    // The workgroups that run one after the other share a tile of the larger operand, and go
    // along the smaller one, which the L2 cache keeps: GPT-2's scores, 4,096 x 768 x 50,257, read
    // their table of 77 MB once, not once for each 64 of the rows (8.0 ms to 5.2).
    const byRows = M * K < K * N;
    const pipelined = target.capability !== undefined && a.unit === 8 && b.unit === 8;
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
    const tileVectors = (operand) => 2 * operand.lines * operand.stride;
    const binding = (operand, input) => `@group(0) @binding(${input}) var<storage, read> input${input}: array<${operand.unit === 8 ? "vec4<u32>" : "u16"}>;`;
    const lines = [
        binding(a, 0),
        binding(b, 1),
        `@group(0) @binding(2) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`,
        "",
        `var<workgroup> tileA: array<vec4<u32>, ${tileVectors(a)}>;`,
        `var<workgroup> tileB: array<vec4<u32>, ${tileVectors(b)}>;`,
        `var<workgroup> sums: array<f32, ${WARPS * T * T}>;`,
        ...[a, b].flatMap((operand, input) => (operand.unit === 8 ? [] : wordsOf(operand, input))),
        "",
        `@compute @workgroup_size(${LANES})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {",
        `    let row0 = group.${byRows ? "x" : "y"} * ${BM}u;`,
        `    let col0 = group.${byRows ? "y" : "x"} * ${BN}u;`,
        `    let aBase = group.z * ${(M * K) / a.unit}u;`,
        `    let bBase = ${batched ? `group.z * ${(K * N) / b.unit}u` : "0u"};`,
        `    let cBase = group.z * ${M * N}u;`,
        `    let warp = lane / ${SUBGROUP}u;`,
        `    let warpRow = (warp / ${BN / WN}u) * ${WM}u;`,
        `    let warpCol = (warp % ${BN / WN}u) * ${WN}u;`,
        `    let mine = warp * ${T * T}u;`,
        ...placesOf(a),
        ...placesOf(b),
        ...sums.map(([i, j]) => `    var sum${i}_${j} = subgroup_matrix_result<f32, ${T}, ${T}>(0.0);`),
        // The first stage, then a tile along the sum an iteration, the next loaded as it goes; on
        // "cuda" (a target with a compute capability) at the end of the one before, since ptxas moved
        // loads at the top down to their stores after the products and waited for them there (GPT-2's
        // qkv dX: 0.35 ms to 0.26; on "vulkan" that order took 0.21 ms to 0.51; loaded 16 bits at a
        // time, its scores' gradient 13.8 ms to 16.2).
        ...loadLines(a, "0u", "first"),
        ...loadLines(b, "0u", "first"),
        ...storeLines(a, "first", ""),
        ...storeLines(b, "first", ""),
        ...(pipelined ? [...loadLines(a, `${BK}u`, "next"), ...loadLines(b, `${BK}u`, "next")] : []),
        "    workgroupBarrier();",
        `    for (var k = 0u; k < ${K}u; k += ${BK}u) {`,
        `        let stage = (k / ${BK}u) % 2u;`,
        ...(pipelined ? [] : indent([...loadLines(a, `k + ${BK}u`, "next"), ...loadLines(b, `k + ${BK}u`, "next")])),
        `        let fromA = stage * ${a.lines * a.stride}u;`,
        `        let fromB = stage * ${b.lines * b.stride}u;`,
        ...indent(multiplyLines(dtype === "bfloat16" ? "bf16" : "f16", a, b)),
        `        let toA = (1u - stage) * ${a.lines * a.stride}u;`,
        `        let toB = (1u - stage) * ${b.lines * b.stride}u;`,
        ...indent([...storeLines(a, "next", "toA + "), ...storeLines(b, "next", "toB + ")]),
        "        workgroupBarrier();",
        ...(pipelined ? indent([...loadLines(a, `k + ${2 * BK}u`, "next", true), ...loadLines(b, `k + ${2 * BK}u`, "next", true)]) : []),
        "    }",
        ...sums.flatMap(written),
        "}"
    ];
    const [rows, columns] = [Math.ceil(M / BM), Math.ceil(N / BN)];
    return { "source": shader.source(lines), "workgroups": byRows ? [rows, columns, count] : [columns, rows, count], "count": count * M * N };
}
