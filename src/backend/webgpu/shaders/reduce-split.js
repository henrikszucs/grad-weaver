// Reductions with few results, each a long sum: split into chunks that a workgroup each adds
// up, then combined, by a second dispatch or, where the device has a fence of its scope, by the
// last workgroup of each result to finish (last-workgroup.js). Kernel selection prefers them by
// cost where that pays (splitPays).

import { BYTES, perElement, shaderFor, treeCombine, usesOf, WORKGROUP, ZERO } from "../wgsl/index.js";
import { columnsOf } from "./groups.js";
import { keepPartial, LAST_FLAG, lastAdds, lastBindings, levelsOf, onePass, partialAt } from "./last-workgroup.js";
import { finishOf, reductionGeometry, smallestOf } from "./reduce.js";

// A reduction with few results, each a long sum (the gradient of a bias per channel, or a sum of
// everything), gives reduceShader few workgroups: most of a GPU would idle. Split instead: each
// result's elements are cut into chunks, a workgroup sums each chunk into the kernel's scratch
// memory, and a second dispatch combines the chunks of each result. The workgroups of one chunk
// of every result run side by side. Results that are columns (a reduction over the leading axes:
// the gradient of a bias per channel of images, channels last) are summed as the normalization's
// groups are (columnsOf() of groups.js): a workgroup takes neighbouring columns and a chunk of
// their rows, so that its invocations read neighbouring memory, where a workgroup per result read
// a column a row apart each; and they are split whatever their number, from COLUMN_WORK elements
// on, where an invocation per result left most of a GPU idle (2,048 channels of 784 rows are 8
// workgroups).
const SPLIT_CHUNK = 4096;
const SPLIT_RESULTS = 256;
const COLUMN_WORK = 2 ** 18;

// True if splitting a reduction pays: few results, of more than one chunk each; or columns of
// enough elements.
export function splitPays(node) {
    const { shape } = node.inputs[0];
    const { results, count } = reductionGeometry(shape, node.attrs.axes);
    return (results < SPLIT_RESULTS && count > SPLIT_CHUNK) || (results * count >= COLUMN_WORK && columnsOf(shape, node.attrs.axes, results, count) !== null);
}

// reduceSum, reduceMean and reduceMax, split (see above). Returns { passes, scratch, constants }.
// In two passes, each binds the input, the scratch memory (the partial results, in the type they
// are calculated in), then the result. In one (last-workgroup.js), it binds the input, the
// counters (the kernel's constant, which it writes), the partial results as their bits, then the
// result; or, of one chunk a result, the input and the result. With `prologue`, the input is
// worked out as it is read, from other inputs (the "vulkan" generator's reductions of element-wise
// work: ../../vulkan/kernels/reduction-prologues.js): prologue(shader) gives { declarations,
// helpers }, the bindings of those inputs from 0 on, and the functions with value0(index: u32),
// element `index` of the input as the type its dtype is calculated in; the rest follow them.
export function reduceSplitPasses(node, target, prologue = null) {
    const shader = shaderFor(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const geometry = reductionGeometry(x.shape, node.attrs.axes);
    const { results, count } = geometry;
    const type = shader.computeOf(dtype);
    const max = node.op === "reduceMax";
    const combine = max ? (a, b) => shader.max(a, b, type) : (a, b) => `${a} + ${b}`;
    const finish = finishOf(node.op, count, type);
    // What a result is with no elements: the largest of nothing is the smallest value, a sum of
    // nothing is 0 (and a mean of nothing NaN, see finishOf()).
    const empty = max ? smallestOf(dtype, type) : ZERO[type];
    const columns = columnsOf(x.shape, node.attrs.axes, results, count);
    // Of columns, element r of result o is at r * results + o: no division to find it.
    const [base, offset] = columns === null ? [geometry.base, geometry.offset] : ["o", `r * ${results}u`];
    const chunks = columns?.chunks ?? Math.ceil(count / SPLIT_CHUNK);
    const items = results * chunks;
    // The workgroups of the first pass: one per result and chunk, or per block of columns and chunk.
    const groups = columns === null ? items : columns.blocks * chunks;
    const gridX = Math.max(1, Math.min(groups, shader.maxWorkgroups));
    // In one pass where the device can (without elements there are no chunks: the second pass alone
    // writes the results); of one chunk a result, its workgroup writes it.
    const one = chunks > 0 && onePass(target, type);
    const direct = one && chunks === 1;
    const given = prologue === null ? null : prologue(shader);
    const inputs = given === null ? [`@group(0) @binding(0) var<storage, read> input0: array<${shader.layout(x.dtype).storage}>;`] : given.declarations;
    const kept = direct ? [] : (one ? lastBindings(inputs.length) : [`@group(0) @binding(${inputs.length}) var<storage, read_write> scratch: array<${type}>;`]);
    const declarations = [
        ...inputs,
        ...kept,
        `@group(0) @binding(${inputs.length + kept.length}) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`,
        ...(given?.helpers ?? [])
    ];
    const uses = usesOf([...(given === null ? ["input0"] : []), ...(one && !direct ? ["counters"] : []), ...(direct ? [] : ["scratch"]), "output0"]);
    // Element `index` of the input, as the type its dtype is calculated in.
    const element = (index) => (given === null ? shader.load(`input0[${index}]`, x.dtype) : `value0(${index})`);
    // Result o of its value; the partial result of chunk k of result o, at scratch[at].
    const write = (o, value) => `output0[${o}] = ${shader.store(shader.round(finish(value), dtype), dtype)};`;
    const keep = (at, value) => (one ? keepPartial(at, value, type) : `scratch[${at}] = ${value};`);
    const each = {
        declarations, uses, type, empty, combine, base, gridX, results, count, groups, items, chunks, write, "last": one && !direct,
        "keep": direct ? (at, value) => write("o", value) : keep,
        "element": [
            `        let x = ${element(`base + ${offset}`)};`,
            `        sum = ${combine("sum", shader.widen("x", x.dtype, type))};`
        ]
    };
    const partial = columns === null ? chunkPass(each) : columnPass(columns, each);
    const first = { "source": shader.source(partial), "workgroups": [gridX, Math.ceil(groups / gridX), 1], "count": items };
    if (direct) {
        return { "passes": [first], "scratch": 0, "constants": [] };
    }
    if (one) {
        const levels = levelsOf(columns?.blocks ?? results, chunks, columns?.rows ?? WORKGROUP);
        return { "passes": [first], "scratch": 4 * levels.chunks * results, "constants": [levels.counters] };
    }
    const main = perElement(results, shader.maxWorkgroups, "o", uses);
    const combined = [
        ...declarations,
        "",
        ...main.lines,
        // Without elements there are no chunks, and nothing in the scratch memory to start from.
        `    var sum = ${chunks === 0 ? empty : "scratch[o]"};`,
        `    for (var k = 1u; k < ${chunks}u; k++) {`,
        `        sum = ${combine("sum", `scratch[k * ${results}u + o]`)};`,
        "    }",
        `    ${write("o", "sum")}`,
        "}"
    ];
    // Both shaders use the same helpers; each gets the ones the shader object collected.
    return {
        "passes": [first, { "source": shader.source(combined), "workgroups": main.workgroups, "count": results }],
        // At least one element, so that the passes have scratch memory to bind even with no
        // chunks (the plan allocates none for 0 bytes); each of `type`, 8 bytes in f64.
        "scratch": BYTES[type] * Math.max(items, 1),
        "constants": []
    };
}

// The first pass over results that are not columns: a workgroup per result and chunk, its sum
// into scratch[k * results + o]; in one pass, the last of a result's adds them up.
function chunkPass({ declarations, uses, type, empty, combine, base, gridX, results, count, items, chunks, write, keep, last, element }) {
    return [
        ...declarations,
        "",
        `var<workgroup> partial: array<${type}, ${WORKGROUP}>;`,
        ...(last ? [LAST_FLAG] : []),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        ...uses,
        `    let w = group.x + group.y * ${gridX}u;`,
        `    let valid = w < ${items}u;`,
        `    let o = w % ${results}u;`,
        `    let k = w / ${results}u;`,
        `    var sum = ${empty};`,
        "    if (valid) {",
        `        let base = ${base};`,
        `        let end = min((k + 1u) * ${SPLIT_CHUNK}u, ${count}u);`,
        `        for (var r = k * ${SPLIT_CHUNK}u + local.x; r < end; r += ${WORKGROUP}u) {`,
        ...element.map((line) => `    ${line}`),
        "        }",
        "    }",
        ...treeCombine(combine),
        "    if (valid && local.x == 0u) {",
        `        ${keep("w", "partial[0]")}`,
        "    }",
        ...(last ? lastAdds({ "block": "o", "counts": "valid", "chunk": "k", chunks, "down": WORKGROUP }, {
            "merge": (from, length) => [
                `sum = ${empty};`,
                `for (var p = ${from} + local.x; p < ${from} + ${length}; p += ${WORKGROUP}u) {`,
                `    sum = ${combine("sum", partialAt(`p * ${results}u + o`, type))};`,
                "}",
                ...treeCombine(combine).map((line) => line.slice(4))
            ],
            "keep": (at) => ["if (local.x == 0u) {", `    ${keepPartial(`(${at}) * ${results}u + o`, "partial[0]", type)}`, "}"],
            "finish": () => ["if (local.x == 0u) {", `    ${write("o", "partial[0]")}`, "}"]
        }) : []),
        "}"
    ];
}

// The first pass over results that are columns (columnsOf()): a workgroup per block of columns and
// chunk of rows, each invocation a column (result o) along every rows-th row, the rows' results
// combined in a tree, each column's into scratch[k * results + o], as the other pass leaves them;
// in one pass, the last workgroup of a block adds its columns' up, a chunk every rows-th row.
function columnPass({ columns, rows, chunkRows, blocks }, { declarations, uses, type, empty, combine, base, gridX, results, count, groups, chunks, write, keep, last, element }) {
    const tree = (from) => [
        `partial[local.x] = ${from};`,
        "workgroupBarrier();",
        `for (var width = ${rows / 2}u; width > 0u; width = width / 2u) {`,
        "    if (row < width) {",
        `        partial[local.x] = ${combine("partial[local.x]", `partial[local.x + width * ${columns}u]`)};`,
        "    }",
        "    workgroupBarrier();",
        "}"
    ];
    return [
        ...declarations,
        "",
        `var<workgroup> partial: array<${type}, ${WORKGROUP}>;`,
        ...(last ? [LAST_FLAG] : []),
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {",
        ...uses,
        `    let w = group.x + group.y * ${gridX}u;`,
        `    let k = w / ${blocks}u;`,
        `    let row = local.x / ${columns}u;`,
        `    let o = (w % ${blocks}u) * ${columns}u + local.x % ${columns}u;`,
        `    let valid = w < ${groups}u && o < ${results}u;`,
        `    var sum = ${empty};`,
        "    if (valid) {",
        `        let base = ${base};`,
        `        let end = min((k + 1u) * ${chunkRows}u, ${count}u);`,
        `        for (var r = k * ${chunkRows}u + row; r < end; r += ${rows}u) {`,
        ...element.map((line) => `    ${line}`),
        "        }",
        "    }",
        ...tree("sum").map((line) => `    ${line}`),
        "    if (valid && row == 0u) {",
        `        ${keep(`k * ${results}u + o`, "partial[local.x]")}`,
        "    }",
        ...(last ? lastAdds({ "block": `w % ${blocks}u`, "counts": `w < ${groups}u`, "chunk": "k", chunks, "down": rows }, {
            "merge": (from, length) => [
                `sum = ${empty};`,
                `if (o < ${results}u) {`,
                `    for (var p = ${from} + row; p < ${from} + ${length}; p += ${rows}u) {`,
                `        sum = ${combine("sum", partialAt(`p * ${results}u + o`, type))};`,
                "    }",
                "}",
                ...tree("sum")
            ],
            "keep": (at) => [`if (row == 0u && o < ${results}u) {`, `    ${keepPartial(`(${at}) * ${results}u + o`, "partial[local.x]", type)}`, "}"],
            "finish": () => [`if (row == 0u && o < ${results}u) {`, `    ${write("o", "partial[local.x]")}`, "}"]
        }) : []),
        "}"
    ];
}
