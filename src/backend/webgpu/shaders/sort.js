// The shaders of argSort (ops/definitions/sort.js): a bitonic network over each row's positions,
// padded to a power of two. Its comparison is a strict order of positions, by value in argMax's
// order (NaN above every number, -0 and +0 equal), then by position, so the network gives the
// stable order, however it swaps. Each slot holds a position with its key (the value, as the
// type it is calculated in). A row of up to `slots` positions (as many as a workgroup's memory
// holds, from the device's target) is sorted in workgroup memory, several rows to a workgroup
// where they are short. A longer row is sorted in blocks of `slots`, which are then merged in
// scratch memory: an invocation per pair of positions while the pairs lie a block or more apart,
// then in workgroup memory again. The design had a radix sort for long rows; the network compares
// two values at a time, and its passes are the same for every dtype.

import { sizeOf } from "../../../core/graph/shape.js";
import { around } from "../../../ops/reference/util.js";
import { BYTES, gridFor, perElement, shaderFor, usesOf, WORKGROUP, ZERO } from "../wgsl/index.js";

// The most slots a workgroup sorts, and the workgroup memory taken where the target does not tell.
const MOST_SLOTS = 4096;
const DEFAULT_SHARED = 16384;

// Whether a float of a compute type is NaN, from its bits, as argMax tells it (scan.js).
const isNaN = (value, type) => (type === "f64"
    ? `((bitcast<u64>(${value}) & 0x7fffffffffffffff) > 0x7ff0000000000000)`
    : `((bitcast<u32>(${value}) & 0x7fffffffu) > 0x7f800000u)`);

// The functions of the order: sortLess(a, b), whether value a is below b; and sortBefore(), whether
// position pa (its key ka) comes before pb (kb): positions past the row's end (padding) after
// every other, and among themselves by position. Floats compare by their bits as unsigned
// integers that order as the numbers (sortKey(): -0 as +0, a negative number's bits inverted, a
// positive one's sign set), not by <: WGSL lets a GPU read a subnormal number as 0 in one
// comparison and not in the next, and SwiftShader did, which misplaced -0 beside float32's 1e-40
// (a network needs one order throughout).
function orderFunctions(type, length, descending) {
    const float = type === "f32" || type === "f64";
    const [first, second] = descending ? ["kb", "ka"] : ["ka", "kb"];
    const [unsigned, magnitude, sign] = type === "f64" ? ["u64", "0x7fffffffffffffff", "0x8000000000000000"] : ["u32", "0x7fffffffu", "0x80000000u"];
    const key = float
        ? [
            `fn sortKey(a: ${type}) -> ${unsigned} {`,
            `    let raw = bitcast<${unsigned}>(a);`,
            `    let bits = select(raw, 0, (raw & ${magnitude}) == 0);`,
            `    return select(bits | ${sign}, ~bits, (bits & ${sign}) != 0);`,
            "}",
            ""
        ]
        : [];
    return [
        ...key,
        `fn sortLess(a: ${type}, b: ${type}) -> bool {`,
        `    return ${float ? `!${isNaN("a", type)} && (${isNaN("b", type)} || sortKey(a) < sortKey(b))` : "a < b"};`,
        "}",
        "",
        `fn sortBefore(ka: ${type}, pa: u32, kb: ${type}, pb: u32) -> bool {`,
        `    if (pa >= ${length}u || pb >= ${length}u) {`,
        "        return pa < pb;",
        "    }",
        `    if (sortLess(${first}, ${second})) {`,
        "        return true;",
        "    }",
        `    if (sortLess(${second}, ${first})) {`,
        "        return false;",
        "    }",
        "    return pa < pb;",
        "}",
        ""
    ];
}

// What every pass of a node needs: its sizes, the type of its keys, how to read a key and where
// a row starts, and the bindings of a pass (x, the scratch memory, the result).
function sortOf(node, target) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const [outer, length, inner] = around(x.shape, node.attrs.axis);
    const type = shader.computeOf(x.dtype);
    const padded = 2 ** Math.ceil(Math.log2(Math.max(length, 1)));
    let slots = MOST_SLOTS;
    while (slots > 2 && slots * (BYTES[type] + 4) > (target.sharedPerBlock ?? DEFAULT_SHARED)) {
        slots /= 2;
    }
    const start = (row) => (inner === 1 ? `${row} * ${length}u` : `(${row} / ${inner}u) * ${length * inner}u + ${row} % ${inner}u`);
    return {
        shader, x, type, length, inner, padded, slots,
        "rows": outer * inner,
        "functions": orderFunctions(type, length, node.attrs.descending),
        start,
        // The key of position `position` of the row starting at `first`, or 0 past the row's end.
        "key": (name, first, position, valid = "true") => [
            `var ${name} = ${ZERO[type]};`,
            `if (${valid} && ${position} < ${length}u) {`,
            `    ${name} = ${shader.load(`input0[${first} + ${position}${inner === 1 ? "" : ` * ${inner}u`}]`, x.dtype)};`,
            "}"
        ],
        "bindings": (scratch, result) => {
            const names = ["input0", ...(scratch ? ["scratch"] : []), ...(result ? ["output0"] : [])];
            const types = { "input0": shader.layout(x.dtype).storage, "scratch": "u32", "output0": "i32" };
            return {
                "lines": names.map((name, binding) => `@group(0) @binding(${binding}) var<storage, ${name === "input0" ? "read" : "read_write"}> ${name}: array<${types[name]}>;`),
                "uses": usesOf(names)
            };
        }
    };
}

/**
 * A pass that sorts in workgroup memory: `segments` segments of `size` slots to a workgroup, each
 * a block of a row's padded positions (the whole row where `blocks` is 1). It loads them from x
 * (the positions in their order) or, with `merge`, from scratch memory; runs the network's stages
 * of `ks` (each k from the first to the second) on them, each j from k/2 or `merge`'s first j
 * down to 1; and writes the positions to scratch memory, or the row's to the result with `last`.
 */
function localPass(sort, { size, segments, blocks, ks: [kFrom, kTo], merge = null, last }) {
    const { shader, type, length, inner, padded, rows } = sort;
    const pairs = segments * size / 2;
    const width = Math.min(WORKGROUP, pairs);
    const groups = Math.ceil(rows * blocks / segments);
    const grid = gridFor(groups, 1, shader.maxWorkgroups);
    const { lines, uses } = sort.bindings(blocks > 1, last);
    const scratch = (row, slot) => `scratch[${row} * ${padded}u + ${slot}]`;
    // The segment of slot `s` of the workgroup's memory, its row, and the slot's place in the row.
    const place = (s) => [
        `let segment = group + ${s} / ${size}u;`,
        `let valid = segment < ${rows * blocks}u;`,
        `let row = segment / ${blocks}u;`,
        `let at = (segment % ${blocks}u) * ${size}u + ${s} % ${size}u;`,
        `let first = ${sort.start("row")};`
    ];
    const stage = [
        `for (var t = local.x; t < ${pairs}u; t += ${width}u) {`,
        `    let u = t % ${size / 2}u;`,
        `    let i = (t / ${size / 2}u) * ${size}u + 2u * u - (u & (j - 1u));`,
        "    let l = i + j;",
        `    let up = ((((group + i / ${size}u) % ${blocks}u) * ${size}u + i % ${size}u) & k) == 0u;`,
        "    let ka = keys[i];",
        "    let pa = order[i];",
        "    let kb = keys[l];",
        "    let pb = order[l];",
        "    if (sortBefore(kb, pb, ka, pa) == up) {",
        "        keys[i] = kb;",
        "        order[i] = pb;",
        "        keys[l] = ka;",
        "        order[l] = pa;",
        "    }",
        "}",
        "workgroupBarrier();"
    ];
    const indent = (body, depth) => body.map((line) => `${" ".repeat(4 * depth)}${line}`);
    const stages = merge === null
        ? [`for (var k = ${kFrom}u; k <= ${kTo}u; k <<= 1u) {`, "    for (var j = k >> 1u; j > 0u; j >>= 1u) {", ...indent(stage, 2), "    }", "}"]
        : [`let k = ${kFrom}u;`, `for (var j = ${merge}u; j > 0u; j >>= 1u) {`, ...indent(stage, 1), "}"];
    const source = shader.source([
        ...lines,
        "",
        `var<workgroup> keys: array<${type}, ${segments * size}>;`,
        `var<workgroup> order: array<u32, ${segments * size}>;`,
        "",
        ...sort.functions,
        `@compute @workgroup_size(${width})`,
        "fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        ...uses,
        `    let group = (id.x + id.y * ${grid.stride}u) * ${segments}u;`,
        `    for (var s = local.x; s < ${segments * size}u; s += ${width}u) {`,
        ...indent(place("s"), 2),
        `        var position = ${merge === null ? "at" : "0u"};`,
        ...(merge === null ? [] : ["        if (valid) {", `            position = ${scratch("row", "at")};`, "        }"]),
        ...indent(sort.key("value", "first", "position", "valid"), 2),
        "        keys[s] = value;",
        "        order[s] = position;",
        "    }",
        "    workgroupBarrier();",
        ...indent(stages, 1),
        `    for (var s = local.x; s < ${segments * size}u; s += ${width}u) {`,
        ...indent(place("s"), 2),
        ...(last
            ? [`        if (valid && at < ${length}u) {`, `            output0[first + at${inner === 1 ? "" : ` * ${inner}u`}] = i32(order[s]);`, "        }"]
            : ["        if (valid) {", `            ${scratch("row", "at")} = order[s];`, "        }"]),
        "    }",
        "}"
    ]);
    return { source, "workgroups": grid.workgroups, "count": groups * width, "result": last };
}

// A pass over scratch memory: an invocation per pair of positions j apart, in a stage of k.
function globalPass(sort, k, j) {
    const { shader, padded, rows } = sort;
    const pairs = rows * padded / 2;
    const { lines, uses } = sort.bindings(true, false);
    const head = perElement(pairs, shader.maxWorkgroups, "t", uses);
    const source = shader.source([
        ...lines,
        "",
        ...sort.functions,
        ...head.lines,
        `    let row = t / ${padded / 2}u;`,
        `    let u = t % ${padded / 2}u;`,
        `    let i = 2u * u - (u & ${j - 1}u);`,
        `    let l = i + ${j}u;`,
        `    let base = row * ${padded}u;`,
        "    let pa = scratch[base + i];",
        "    let pb = scratch[base + l];",
        `    let first = ${sort.start("row")};`,
        ...sort.key("ka", "first", "pa").map((line) => `    ${line}`),
        ...sort.key("kb", "first", "pb").map((line) => `    ${line}`),
        `    if (sortBefore(kb, pb, ka, pa) == ((i & ${k}u) == 0u)) {`,
        "        scratch[base + i] = pb;",
        "        scratch[base + l] = pa;",
        "    }",
        "}"
    ]);
    return { source, "workgroups": head.workgroups, "count": pairs, "result": false };
}

/** argSort's passes: { passes, scratch }. */
export function argSortPasses(node, target) {
    const sort = sortOf(node, target);
    const { shader, length, padded, slots, rows } = sort;
    if (length <= 1) {
        const count = sizeOf(node.output.shape);
        const head = perElement(count, shader.maxWorkgroups, "i", usesOf(["output0"]));
        const source = shader.source(["@group(0) @binding(0) var<storage, read_write> output0: array<i32>;", "", ...head.lines, "    output0[i] = 0i;", "}"]);
        return { "passes": [{ source, "workgroups": head.workgroups, count, "inputs": [] }], "scratch": 0 };
    }
    if (padded <= slots) {
        // Whole rows in workgroup memory, as many to a workgroup as WORKGROUP invocations sort.
        const segments = Math.max(1, Math.floor(Math.min(slots, 2 * WORKGROUP) / padded));
        return { "passes": [localPass(sort, { "size": padded, segments, "blocks": 1, "ks": [2, padded], "last": true })], "scratch": 0 };
    }
    const blocks = padded / slots;
    const passes = [localPass(sort, { "size": slots, "segments": 1, blocks, "ks": [2, slots], "last": false })];
    for (let k = 2 * slots; k <= padded; k *= 2) {
        for (let j = k / 2; j >= slots; j /= 2) {
            passes.push(globalPass(sort, k, j));
        }
        passes.push(localPass(sort, { "size": slots, "segments": 1, blocks, "ks": [k, k], "merge": slots / 2, "last": k === padded }));
    }
    return { passes, "scratch": 4 * rows * padded };
}
