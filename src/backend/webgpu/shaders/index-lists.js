// The lists of each row's positions along which scatterAdd's and indexAdd's listed kernels add
// (gather.js, pick.js), and indexMax's keeps the largest, and the row an index names. For each of
// `rows` rows, the positions whose index names it are linked in their order in scratch memory:
// scratch[row] the first, scratch[rows + p] the one after position p, NONE where there is none; an
// invocation per result element then goes along its row's list (foldAlongList()). The lists are made by a stable radix
// sort of the positions by their row, a digit of 8 bits at a time, then a pass that links the
// neighbours of each row: work that grows with the indices. A pass that gave each row an
// invocation reading every index made them before, work of the rows times the indices (Cora's
// 2,708 nodes and 13,264 edges: 90% of a graph network's training step on "cuda",
// docs/plans/done/2026-12-21-zoo-gaps-and-float32.md). A block of positions counts and ranks its
// digits by reading them from workgroup memory, without atomics: the lists are the same each run.

import { sizeOf } from "../../../core/graph/shape.js";
import { perElement, shaderFor, usesOf, ZERO } from "../wgsl/index.js";

const NONE = "0xffffffffu";
// The positions a workgroup sorts at once, and the buckets of a digit.
const BLOCK = 256;
const BUCKETS = 256;

// The row an index names, and whether it names one, for an index (read with shader.load())
// calculated as i32 or u32 (narrower integers are calculated in those). An index that names no
// row picks zeros and adds nothing (see ops/definitions/gather.js). gather, indexSelect and
// indexAdd use it too.
export function rowOf(shader, indexDType, rows) {
    return shader.computeOf(indexDType) === "i32"
        ? { "valid": (index) => `(${index} >= 0i && ${index} < ${rows}i)`, "row": (index) => `u32(max(${index}, 0i))`, "named": (index, row) => `${index} == i32(${row})` }
        : { "valid": (index) => `(${index} < ${rows}u)`, "row": (index) => index, "named": (index, row) => `${index} == ${row}` };
}

// The digits a key from 0 to `rows` takes (`rows`: an index that names no row).
const digitsOf = (rows) => Math.max(1, Math.ceil(Math.ceil(Math.log2(rows + 1)) / 8));

/** The bytes of scratch memory the lists take: the lists, two arrays of positions, the digits' counts. */
export function indexListsBytes(rows, positions) {
    return 4 * Math.max(rows + 3 * positions + BUCKETS * Math.ceil(positions / BLOCK), 1);
}

/**
 * The passes that make the lists of `rows` rows from `indices`, the node's input `input`: clear
 * the rows' first positions, then a digit at a time count each block's digits, add the counts up
 * into offsets, and place the positions; then link each position to the next of its row. Each
 * binds the indices, then the scratch memory, and writes no result.
 */
export function indexListsPasses(target, indices, rows, input) {
    const shader = shaderFor(target);
    const positions = sizeOf(indices.shape);
    const blocks = Math.ceil(positions / BLOCK);
    const index = rowOf(shader, indices.dtype, rows);
    const counts = rows + 3 * positions;
    // The two arrays of positions a digit's pass reads from and writes to, in turn.
    const array = (pass) => rows + (pass % 2 === 0 ? 1 : 2) * positions;
    const head = [
        `@group(0) @binding(0) var<storage, read> input0: array<${shader.layout(indices.dtype).storage}>;`,
        "@group(0) @binding(1) var<storage, read_write> scratch: array<u32>;",
        ""
    ];
    const uses = usesOf(["input0", "scratch"]);
    // The key of the position `pos` as `name`: its row, or `rows` where it names none.
    const key = (pos, name) => [
        `let ${name}Index = ${shader.load(`input0[${pos}]`, indices.dtype)};`,
        `let ${name} = select(${rows}u, ${index.row(`${name}Index`)}, ${index.valid(`${name}Index`)});`
    ];
    const gridX = Math.max(1, Math.min(blocks, shader.maxWorkgroups));
    const perBlock = (body) => ({
        "source": shader.source([
            ...head,
            `var<workgroup> digits: array<u32, ${BLOCK}>;`,
            "",
            `@compute @workgroup_size(${BLOCK})`,
            "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
            ...uses,
            `    let block = group.x + group.y * ${gridX}u;`,
            `    if (block >= ${blocks}u) {`,
            "        return;",
            "    }",
            ...body.map((line) => `    ${line}`),
            "}"
        ]),
        "workgroups": [gridX, Math.ceil(blocks / gridX), 1],
        "count": blocks * BLOCK
    });
    // A block's digits into workgroup memory: `digit` of position `pos` (BUCKETS past the positions).
    const digitOf = (pass) => [
        `let p = block * ${BLOCK}u + local.x;`,
        `var digit = ${BUCKETS}u;`,
        "var pos = 0u;",
        `if (p < ${positions}u) {`,
        `    pos = ${pass === 0 ? "p" : `scratch[${array(pass - 1)}u + p]`};`,
        ...key("pos", "row").map((line) => `    ${line}`),
        `    digit = (row >> ${8 * pass}u) & ${BUCKETS - 1}u;`,
        "}",
        "digits[local.x] = digit;",
        "workgroupBarrier();"
    ];
    const clear = perElement(rows, shader.maxWorkgroups, "r", uses);
    const passes = [{ "source": shader.source([...head, ...clear.lines, `    scratch[r] = ${NONE};`, "}"]), "workgroups": clear.workgroups, "count": rows }];
    for (let pass = 0; pass < digitsOf(rows); pass++) {
        passes.push(perBlock([
            ...digitOf(pass),
            "var count = 0u;",
            `for (var j = 0u; j < ${BLOCK}u; j++) {`,
            "    count += select(0u, 1u, digits[j] == local.x);",
            "}",
            `scratch[${counts}u + local.x * ${blocks}u + block] = count;`
        ]));
        passes.push({
            "source": shader.source([
                ...head,
                `var<workgroup> totals: array<u32, ${BUCKETS}>;`,
                "",
                `@compute @workgroup_size(${BUCKETS})`,
                "fn main(@builtin(local_invocation_id) local: vec3u) {",
                ...uses,
                "    var total = 0u;",
                `    for (var b = 0u; b < ${blocks}u; b++) {`,
                `        total += scratch[${counts}u + local.x * ${blocks}u + b];`,
                "    }",
                "    totals[local.x] = total;",
                "    workgroupBarrier();",
                "    if (local.x == 0u) {",
                "        var sum = 0u;",
                `        for (var t = 0u; t < ${BUCKETS}u; t++) {`,
                "            let each = totals[t];",
                "            totals[t] = sum;",
                "            sum += each;",
                "        }",
                "    }",
                "    workgroupBarrier();",
                "    var running = totals[local.x];",
                `    for (var b = 0u; b < ${blocks}u; b++) {`,
                `        let at = ${counts}u + local.x * ${blocks}u + b;`,
                "        let each = scratch[at];",
                "        scratch[at] = running;",
                "        running += each;",
                "    }",
                "}"
            ]),
            "workgroups": [1, 1, 1],
            "count": blocks > 0 ? BUCKETS : 0
        });
        passes.push(perBlock([
            ...digitOf(pass),
            `if (p < ${positions}u) {`,
            "    var rank = 0u;",
            "    for (var j = 0u; j < local.x; j++) {",
            "        rank += select(0u, 1u, digits[j] == digit);",
            "    }",
            `    scratch[${array(pass)}u + scratch[${counts}u + digit * ${blocks}u + block] + rank] = pos;`,
            "}"
        ]));
    }
    const sorted = array(digitsOf(rows) - 1);
    const link = perElement(positions, shader.maxWorkgroups, "k", uses);
    passes.push({
        "source": shader.source([
            ...head,
            ...link.lines,
            ...[
                `let pos = scratch[${sorted}u + k];`,
                ...key("pos", "row"),
                `var next = ${NONE};`,
                `if (k + 1u < ${positions}u) {`,
                `    let after = scratch[${sorted}u + k + 1u];`,
                ...key("after", "afterRow").map((line) => `    ${line}`),
                "    if (afterRow == row) {",
                "        next = after;",
                "    }",
                "}",
                `scratch[${rows}u + pos] = next;`,
                `if (row < ${rows}u) {`,
                "    var starts = k == 0u;",
                "    if (!starts) {",
                `        let before = scratch[${sorted}u + k - 1u];`,
                ...key("before", "beforeRow").map((line) => `        ${line}`),
                "        starts = beforeRow != row;",
                "    }",
                "    if (starts) {",
                "        scratch[row] = pos;",
                "    }",
                "}"
            ].map((line) => `    ${line}`),
            "}"
        ]),
        "workgroups": link.workgroups,
        "count": positions
    });
    return passes.map((pass) => ({ ...pass, "inputs": [input], "result": false }));
}

/**
 * The lines of a shader that take the values along the list of row `row` (a WGSL expression) into
 * a variable: `kept` is { name, start, take(value) }, the variable, its first value, and the
 * statement that takes in a value; `value(p)` gives the expression of the stored value at position
 * `p`, of dtype `from`, widened to `type`. A list is at most as long as the indices: the bound
 * keeps the loop finite whatever the memory holds.
 */
export function foldAlongList(shader, kept, row, rows, positions, value, from, type) {
    return [
        `    var ${kept.name} = ${kept.start};`,
        `    var p = scratch[${row}];`,
        `    for (var n = 0u; n < ${positions}u && p != ${NONE}; n++) {`,
        `        let v = ${shader.load(value("p"), from)};`,
        `        ${kept.take(shader.widen("v", from, type))}`,
        `        p = scratch[${rows}u + p];`,
        "    }"
    ];
}

/** The sum along a list into `sum`, as foldAlongList() takes values. */
export const summed = (type) => ({ "name": "sum", "start": ZERO[type], "take": (value) => `sum += ${value};` });

/** The lines of a shader that add up `sum` along the list of row `row` (foldAlongList()). */
export function sumAlongList(shader, row, rows, positions, value, from, type) {
    return foldAlongList(shader, summed(type), row, rows, positions, value, from, type);
}

/** The bindings of a pass that adds along lists: the values, the lists, the result. */
export function listedBuffers(shader, values, dtype) {
    return [
        `@group(0) @binding(0) var<storage, read> input1: array<${shader.layout(values).storage}>;`,
        "@group(0) @binding(1) var<storage, read_write> scratch: array<u32>;",
        `@group(0) @binding(2) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`
    ];
}
