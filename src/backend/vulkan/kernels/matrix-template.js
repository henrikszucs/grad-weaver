// The template of the products on the GPU's matrix units (the subgroup matrices of the WGSL
// compiler: ../wgsl/matrices.js), of 16-bit floats summed in f32: what matmul's kernel
// (matrix-product.js) and the convolutions' (conv-matrices.js) share, each operand's loads their
// own. Products of 16-bit floats are exact in f32: only the order of the sums differs from other
// kernels'.
//
// A workgroup of 4 subgroups takes a tile of 64 x 128 results, a subgroup 32 x 64 of them (2 x 4
// matrices of 16 x 16 sums). Along the sum, tiles of 32 are copied into workgroup memory, two
// stages of it: each invocation loads its share of the next tiles (16 bytes a load, 8 values)
// while the subgroups multiply the current ones, and stores it into the other stage after, one
// barrier a tile. A tile is copied as its operand lies in memory (`kLines`: the sum runs along its
// lines), its lines padded by 16 bytes, which keeps the matrix units' reads of 8 lines from sharing
// banks (unpadded, 4096³ took 2.15 ms, not 1.94); a tile whose lines are the sum's is read
// row-major as A, column-major as B. Measured on the RTX 3090 (2026-12-16), 4,096³ bfloat16 values
// took 1.90 ms, 72 TFLOPS (torch.matmul: 63 to 70); tiles of 128 x 128 with subgroups of 64 x 64:
// 71; 8 subgroups of 64 x 32: 67; tiles of 64 along the sum: 64. The sums are stored a matrix at a
// time into workgroup memory, from which each invocation rounds 8 of them to the result's dtype and
// writes those inside the result, [M, N] row-major. Where the results' tiles are too few to fill
// the GPU and the sum is long (a convolution's kernel gradient, over the batch and every
// position), the sum is split into chunks, a workgroup each, whose sums go to scratch memory in
// f32; a second pass adds them up and rounds them (matricesPasses()).

import { perElement, shaderFor } from "../../webgpu/wgsl/index.js";
import { resultsOf } from "./matrix-results.js";

export const T = 16;
export const BK = 32;
const [WM, WN] = [32, 64];
export const SUBGROUP = 32;
const WARPS = 4;
export const LANES = WARPS * SUBGROUP;
export const MAX_WORKGROUPS = 65535;
// The tile of results a workgroup takes: 64 x 128, its subgroups 2 x 2; or where the results are at
// most 64 wide, 128 x 64, its subgroups one above the other, so that half of the wider tile does not
// work out columns that are not there (a 3 x 3 convolution of ResNet-50's 64 channels took 154 µs
// on "cuda", where one of 128 channels, twice the work, took 125).
const WIDE = Object.freeze({ "BM": 64, "BN": 128 });
const TALL = Object.freeze({ "BM": 128, "BN": 64 });
/** The tile of results of a product whose results are `N` wide: { BM, BN }. */
export const tileShapeOf = (N) => (N <= TALL.BN ? TALL : WIDE);
// The smallest tile's sides, for the limits of the workgroups' grid.
export const [BM, BN] = [WIDE.BM, TALL.BN];

/**
 * An operand's tile as it lies in workgroup memory: of A ("a") or B ("b") of a product whose results
 * are `N` wide (tileShapeOf()), the sum along its lines or not (`kLines`): `lines` x `values`, a
 * line's vec4s (`stride`, one of padding), and the loads of 8 values an invocation makes of a
 * stage (`loads`).
 */
export function tileOf(name, kLines, N) {
    const { BM: rows, BN: columns } = tileShapeOf(N);
    const [lines, values] = kLines ? [BK, name === "a" ? rows : columns] : [name === "a" ? rows : columns, BK];
    return { name, kLines, lines, values, "stride": values / 8 + 1, "loads": (lines * values) / 8 / LANES };
}

// Whether load l of an operand needs its bounds checked (fetch()'s `inside` is not "true"), and
// whether that check waits for the store (`late`: a `safe` operand's loads, whose index stays
// inside its buffer, on "cuda": a value chosen right after its load made the warp wait there,
// ptxas putting the choice, a SEL, next to the load; GPT-2's fc dW stalled half its time on them).
const checked = (operand, l) => operand.fetch(l, "0u").inside !== "true";
const late = (operand, l, deferred) => deferred && operand.safe && checked(operand, l);

// Lines that load an invocation's share of an operand's tile at `k` along the sum into registers
// (`prefix`): zeros where its fetch() is outside the matrix (with `deferred`, chosen at the store);
// declared, or set where `declared`.
function loadLines(operand, k, prefix, declared = false, deferred = false) {
    const register = `${prefix}${operand.name.toUpperCase()}`;
    const set = declared ? "" : "var ";
    return Array.from({ "length": operand.loads }, (_, l) => {
        const { inside, value } = operand.fetch(l, k);
        if (!checked(operand, l)) {
            return [`    ${set}${register}${l} = ${value};`];
        }
        if (late(operand, l, deferred)) {
            return [`    ${set}${register}${l} = ${value};`, `    ${set}${register}${l}Inside = ${inside};`];
        }
        return [`    ${set}${register}${l} = vec4<u32>(0u);`, `    if (${inside}) { ${register}${l} = ${value}; }`];
    }).flat();
}

// Lines that store the registers (`prefix`) into the stage at `offset` of an operand's tile.
const storeLines = (operand, prefix, offset, deferred = false) => Array.from({ "length": operand.loads }, (_, l) => {
    const register = `${prefix}${operand.name.toUpperCase()}${l}`;
    return `    tile${operand.name.toUpperCase()}[${offset}${operand.name}To${l}] = ${late(operand, l, deferred) ? `select(vec4<u32>(0u), ${register}, ${register}Inside)` : register};`;
});

// Lines that multiply the stage's tiles into the sums: a subgroup's 2 x 4 matrices, for each 16 of
// the tile's 32 along the sum. A matrix starts at its first line and vec4 in the tile.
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

/**
 * A product kernel on the matrix units: { source, workgroups, count } of a node's pass.
 * - dtype: the result's (bfloat16 or float16, the operands' too); M, N, K, and `count` products
 *   (the workgroups' z, its result at `group.z * M * N`)
 * - operands: [a, b], tileOf()'s with `binding` (its buffer's elements: "vec4<u32>" or "u16"),
 *   `helpers` (lines before main()), `places(l)` (lines run once for an invocation's load l, which
 *   know its line and vec4 in the tile, `${name}Line${l}` and `${name}Vector${l}`, and the
 *   workgroup's `product` of `count`), and `fetch(l,
 *   k)`, the { inside, value } of that load at `k` along the sum (a WGSL condition, "true" where the
 *   sizes need none, and vec4<u32>); `safe` where `value` may be read outside the matrix too
 * - prelude: lines at the start of main() (after row0, col0: the tile's first row and column)
 * - byRows: whether workgroups go along M first (along N where not)
 * - pipelined: whether the next tile is loaded at the end of the iteration before (else at the top)
 * - chunk: with `count` 1, the length of a workgroup's part of the sum (a multiple of BK), whose
 *   sums go to scratch memory, the workgroups' z its parts; or 0
 * - finish: with no chunk, the work that finishes the results in place of their writing
 *   (finished-products.js): finish(shader) gives { bindings, helpers } in the pass's shader, the
 *   lines that bind what it reads besides the operands and what it writes, from binding 2 on, and
 *   those of its functions (resultsOf()); or null
 */
export function matricesPass(target, { dtype, M, N, K, count, operands: [a, b], prelude = [], byRows, pipelined, chunk = 0, finish = null }) {
    const shader = shaderFor(target);
    const indent = (lines) => lines.map((line) => `    ${line}`);
    const shape = tileShapeOf(N);
    const sums = [];
    for (let i = 0; i < WM / T; i++) {
        for (let j = 0; j < WN / T; j++) {
            sums.push([i, j]);
        }
    }
    const finished = finish === null ? null : finish(shader);
    const results = resultsOf(shader, { dtype, M, N, chunk, T, SUBGROUP, sums }, finished?.helpers ?? null);
    // The places of an invocation's loads in the tiles, then the operand's own.
    const places = (operand) => Array.from({ "length": operand.loads }, (_, l) => [
        `    let ${operand.name}Line${l} = (lane + ${l * LANES}u) / ${operand.values / 8}u;`,
        `    let ${operand.name}Vector${l} = (lane + ${l * LANES}u) % ${operand.values / 8}u;`,
        `    let ${operand.name}To${l} = ${operand.name}Line${l} * ${operand.stride}u + ${operand.name}Vector${l};`,
        ...operand.places(l)
    ]).flat();
    const lines = [
        `@group(0) @binding(0) var<storage, read> input0: array<${a.binding}>;`,
        `@group(0) @binding(1) var<storage, read> input1: array<${b.binding}>;`,
        ...(finished === null ? [`@group(0) @binding(2) var<storage, read_write> output0: array<${results.binding}>;`] : finished.bindings),
        "",
        `var<workgroup> tileA: array<vec4<u32>, ${2 * a.lines * a.stride}>;`,
        `var<workgroup> tileB: array<vec4<u32>, ${2 * b.lines * b.stride}>;`,
        ...a.helpers,
        ...b.helpers,
        ...results.helpers,
        "",
        `@compute @workgroup_size(${LANES})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {",
        `    let row0 = group.${byRows ? "x" : "y"} * ${shape.BM}u;`,
        `    let col0 = group.${byRows ? "y" : "x"} * ${shape.BN}u;`,
        ...prelude,
        // The product the workgroup takes (the operands' places read it), and the part of its sum:
        // all of it, or its chunk.
        `    let product = ${chunk > 0 ? "0u" : "group.z"};`,
        `    let kStart = ${chunk > 0 ? `group.z * ${chunk}u` : "0u"};`,
        `    let kEnd = ${chunk > 0 ? `min(kStart + ${chunk}u, ${K}u)` : `${K}u`};`,
        `    let warp = lane / ${SUBGROUP}u;`,
        `    let warpRow = (warp / ${shape.BN / WN}u) * ${WM}u;`,
        `    let warpCol = (warp % ${shape.BN / WN}u) * ${WN}u;`,
        ...places(a),
        ...places(b),
        ...sums.map(([i, j]) => `    var sum${i}_${j} = subgroup_matrix_result<f32, ${T}, ${T}>(0.0);`),
        // The first stage, then a tile along the sum an iteration, the next loaded as it goes; with
        // `pipelined` ("cuda"'s) at the end of the one before, since ptxas moved loads at the top down
        // to their stores after the products and waited for them there (GPT-2's qkv dX: 0.35 ms to
        // 0.26; on "vulkan", whose compiler keeps them apart, that order took 0.21 ms to 0.51).
        ...loadLines(a, "kStart", "first"),
        ...loadLines(b, "kStart", "first"),
        ...storeLines(a, "first", ""),
        ...storeLines(b, "first", ""),
        ...(pipelined ? [...loadLines(a, `kStart + ${BK}u`, "next", false, true), ...loadLines(b, `kStart + ${BK}u`, "next", false, true)] : []),
        "    workgroupBarrier();",
        `    for (var k = kStart; k < kEnd; k += ${BK}u) {`,
        `        let stage = ((k - kStart) / ${BK}u) % 2u;`,
        ...(pipelined ? [] : indent([...loadLines(a, `k + ${BK}u`, "next"), ...loadLines(b, `k + ${BK}u`, "next")])),
        `        let fromA = stage * ${a.lines * a.stride}u;`,
        `        let fromB = stage * ${b.lines * b.stride}u;`,
        ...indent(multiplyLines(dtype === "bfloat16" ? "bf16" : "f16", a, b)),
        `        let toA = (1u - stage) * ${a.lines * a.stride}u;`,
        `        let toB = (1u - stage) * ${b.lines * b.stride}u;`,
        ...indent([...storeLines(a, "next", "toA + ", pipelined), ...storeLines(b, "next", "toB + ", pipelined)]),
        "        workgroupBarrier();",
        ...(pipelined ? indent([...loadLines(a, `k + ${2 * BK}u`, "next", true, true), ...loadLines(b, `k + ${2 * BK}u`, "next", true, true)]) : []),
        "    }",
        ...results.lines,
        "}"
    ];
    const [rows, columns] = [Math.ceil(M / shape.BM), Math.ceil(N / shape.BN)];
    const z = chunk > 0 ? Math.ceil(K / chunk) : count;
    return { "source": shader.source(lines), "workgroups": byRows ? [rows, columns, z] : [columns, rows, z], "count": z * M * N };
}

// Results' tiles that fill the GPU (two workgroups of each of an RTX 3090's 82 multiprocessors);
// a chunk of a split sum is 8 tiles along it at least; its sums take at most SCRATCH bytes.
const FILLED = 160;
const SHORTEST = 8 * BK;
const SCRATCH = 64 * 2 ** 20;

/**
 * The parts that a product's sum is split into ({ M, N, K, count }), where the results' tiles are
 * too few to fill the GPU and the sum is long; under 2 where it is not split.
 */
export function partsOf({ M, N, K, count }) {
    const { BM: rows, BN: columns } = tileShapeOf(N);
    const tiles = count * Math.ceil(M / rows) * Math.ceil(N / columns);
    return count === 1 && tiles < FILLED ? Math.min(Math.ceil((2 * FILLED) / tiles), Math.floor(K / SHORTEST), Math.floor(SCRATCH / (4 * M * N))) : 1;
}

/**
 * The passes of a product kernel on the matrix units (see matricesPass()), for passesKernel():
 * one, or where the results' tiles are few and the sum long (partsOf()), the split sum and the pass
 * that adds its chunks' sums up and rounds them into the result.
 */
export function matricesPasses(target, options) {
    const { dtype, M, N, K } = options;
    const parts = partsOf(options);
    // A finished product's work is done as its results are stored: in one pass.
    if (parts < 2 || options.finish) {
        return { "passes": [matricesPass(target, options)], "scratch": 0 };
    }
    const chunk = Math.ceil(K / parts / BK) * BK;
    const split = { ...matricesPass(target, { ...options, chunk }), "inputs": [0, 1], "result": false };
    const shader = shaderFor(target);
    const each = perElement(M * N, shader.maxWorkgroups, "e");
    const total = Math.ceil(K / chunk);
    const lines = [
        "@group(0) @binding(0) var<storage, read> sums: array<f32>;",
        `@group(0) @binding(1) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`,
        "",
        ...each.lines,
        "    var sum = 0.0;",
        `    for (var p = 0u; p < ${total}u; p++) {`,
        `        sum += sums[p * ${M * N}u + e];`,
        "    }",
        `    output0[e] = ${shader.store(shader.round("sum", dtype), dtype)};`,
        "}"
    ];
    const added = { "source": shader.source(lines), "workgroups": each.workgroups, "count": M * N, "inputs": [], "result": true };
    return { "passes": [split, added], "scratch": total * M * N * 4 };
}
