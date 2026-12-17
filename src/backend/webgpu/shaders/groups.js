// Group sums, which the normalization kernels (normalize.js) are made of: the passes that add up
// terms of the elements of each group of a reduction into a kernel's scratch memory. Every pass
// of a group kernel binds its float32 inputs, its scratch memory, then its result.

import { normalizeAxes } from "../../../core/graph/shape.js";
import { keptSteps } from "../../../ops/reference/util.js";
import { offsetExpression, perElement, usesOf, WORKGROUP } from "../wgsl/index.js";
import { lastBindings } from "./last-workgroup.js";
import { reductionGeometry } from "./reduce.js";

// Groups of a reduction over some axes of x: the elements that share their index along the
// other axes. Kernels of normalization sum terms of the elements of each group. A small group
// is summed by one invocation. A large one is cut into chunks of CHUNK elements, each summed by
// a workgroup, and a second dispatch adds up the partial sums of each group: batch
// normalization has few groups (the channels) of many elements, which one workgroup each would
// leave most of a GPU idle for.
// Groups that are columns (the reduced axes lead, the kept ones follow: the channels of a batch
// normalization of images, channels last) are summed as columns: a workgroup takes COLUMNS
// neighbouring groups and a chunk of their rows, its invocations a column each along every
// (WORKGROUP / COLUMNS)th row, so that neighbours read neighbouring memory; then the rows' sums
// of each column are added in a tree. A workgroup per group and chunk read a group's elements a
// row apart each, every load a cache line of its own (ResNet-50's batch normalizations moved at
// most 264 GB/s). The chunks are as many as make COLUMN_WORKGROUPS workgroups, at most
// MOST_COLUMN_CHUNKS, whose partial sums one invocation a group adds up. ResNet-50's training step
// took 66 ms by the clock with 1,024 workgroups, 65 with 256 and 68 with 128 on "cuda", and the
// kernels' partial sums 67, 22 and 11 MB more than one workgroup a group and chunk of 4,096.
const SMALL_GROUP = 256;
export const CHUNK = 4096;
const COLUMNS = 64;
const COLUMN_WORKGROUPS = 256;
const MOST_COLUMN_CHUNKS = 256;

/**
 * The columns of a reduction over the leading axes of `shape`, `groups` results of `size`
 * elements each: { columns, rows, chunkRows, blocks, chunks }, the workgroup's columns and rows,
 * the rows of a chunk, the workgroups across the groups and the chunks; or null where the groups
 * are not columns, or small. For the reductions' split kernels too (reduce-split.js).
 */
export function columnsOf(shape, axes, groups, size) {
    const reduced = normalizeAxes(axes, shape.length);
    const leading = reduced.length < shape.length && reduced.every((axis) => axis < reduced.length);
    if (!leading || size <= SMALL_GROUP) {
        return null;
    }
    const columns = Math.min(COLUMNS, 2 ** Math.ceil(Math.log2(groups)));
    const rows = WORKGROUP / columns;
    const blocks = Math.ceil(groups / columns);
    const chunks = Math.max(1, Math.min(MOST_COLUMN_CHUNKS, Math.ceil(COLUMN_WORKGROUPS / blocks), Math.ceil(size / rows)));
    const chunkRows = Math.ceil(size / chunks / rows) * rows;
    return { columns, rows, chunkRows, blocks, "chunks": Math.ceil(size / chunkRows) };
}

// The groups of a reduction over `axes` of x: how many, their size, their chunks, and the
// offsets that find their elements; `columns` where they are columns (columnsOf()).
export function groupLayout(x, axes) {
    // Offset in x of the first element of group g, and of element e of a group from there.
    const { results, count, base, offset } = reductionGeometry(x.shape, axes, ["g", "e"]);
    const columns = columnsOf(x.shape, axes, results, count);
    return {
        "groups": results,
        "size": count,
        "chunks": columns?.chunks ?? (count <= SMALL_GROUP ? 1 : Math.ceil(count / CHUNK)),
        columns,
        // Of columns, element e of group g is at e * groups + g: no division to find it.
        "base": columns === null ? base : "g",
        "element": columns === null ? offset : `e * ${results}u`,
        // The group of element i of x.
        "groupOf": offsetExpression("i", x.shape, keptSteps(x.shape, new Set(normalizeAxes(axes, x.shape.length))))
    };
}

// The buffers of a group kernel's `inputCount` inputs, its scratch memory and its result.
export const namesOf = (inputCount) => [...Array.from({ "length": inputCount }, (_, index) => `input${index}`), "scratch", "output0"];

// The first input of a group kernel as a pass reads it: its buffer's element type (`storage`), and
// `read(at)`, the WGSL of its element at `at` as f32. Float32's by default; a kernel of a narrower
// input (reduceWidened's variance of bfloat16) gives its own, the same in every pass.
export const F32_INPUT = Object.freeze({ "storage": "f32", "read": (at) => `input0[${at}]` });

/**
 * One dispatch of a group kernel. Every dispatch of a kernel binds the same buffers: its float32
 * inputs (the first as `input0` says), the kernel's scratch memory, then its result; with `last`,
 * a sum in one pass (last-workgroup.js), the counters before the scratch memory, which holds the
 * partial sums as atomics; with `outputs` above one, results output0, output1, ... (a mean and a
 * variance: ../../vulkan/kernels/statistics.js). Each is named once in every shader (usesOf()), so
 * that the layout WebGPU derives from the shader has them all: `head` holds the lines that open
 * main(), with those names, and `body` the rest of it.
 */
export function groupPass(inputCount, declarations, head, body, workgroups, count, input0 = F32_INPUT, last = false, outputs = 1) {
    const lines = [
        ...Array.from({ "length": inputCount }, (_, index) => `@group(0) @binding(${index}) var<storage, read> input${index}: array<${index === 0 ? input0.storage : "f32"}>;`),
        ...(last ? lastBindings(inputCount) : [`@group(0) @binding(${inputCount}) var<storage, read_write> scratch: array<f32>;`]),
        ...Array.from({ "length": outputs }, (_, k) => `@group(0) @binding(${inputCount + (last ? 2 : 1) + k}) var<storage, read_write> output${k}: array<f32>;`),
        ...declarations,
        "",
        ...head,
        ...body.map((line) => `    ${line}`),
        "}"
    ];
    return { "source": lines.join("\n"), workgroups, count };
}

// One invocation per item (a group, or an element), on a grid that fits the device.
export function perItem(inputCount, items, body, maxWorkgroups, input0 = F32_INPUT) {
    const { lines, workgroups } = perElement(items, maxWorkgroups, "item", usesOf(namesOf(inputCount)));
    return groupPass(inputCount, [], lines, body, workgroups, items, input0);
}

/**
 * The passes that add up `terms` (WGSL expressions of the element at offset `at` of x, after the
 * statements `setup`, which may use its group g) over each group, into
 * scratch[stats + g * terms.length + t]. Partial sums go to scratch[partials ...], where a group
 * has more than one chunk; a group of one chunk larger than SMALL_GROUP is summed by a workgroup
 * all the same, into its sums at once (one invocation a group left ResNet-50's normalizeGrad, of
 * 3136 elements a group, a few workgroups: 2.5 ms a dispatch on "cuda", 0.24 on "vulkan").
 */
export function groupSums(layout, inputCount, { terms, setup = [], stats, partials, input0 = F32_INPUT }, maxWorkgroups) {
    const { groups, size, chunks } = layout;
    const count = terms.length;
    const sums = terms.map((_, t) => `var sum${t} = 0.0;`);
    const add = terms.map((term, t) => `sum${t} += ${term};`);
    const element = [`let at = base + ${layout.element};`, ...setup];
    if (size <= SMALL_GROUP) {
        return [perItem(inputCount, groups, [
            "let g = item;",
            `let base = ${layout.base};`,
            ...sums,
            `for (var e = 0u; e < ${size}u; e++) {`,
            ...[...element, ...add].map((line) => `    ${line}`),
            "}",
            ...terms.map((_, t) => `scratch[${stats}u + g * ${count}u + ${t}u] = sum${t};`)
        ], maxWorkgroups, input0)];
    }
    const sumsOf = { sums, add, element, terms, "into": chunks === 1 ? stats : partials, input0 };
    const partial = layout.columns === null ? chunkPass(layout, inputCount, sumsOf, maxWorkgroups) : columnPass(layout, inputCount, sumsOf, maxWorkgroups);
    if (chunks === 1) {
        return [partial];
    }
    const combine = perItem(inputCount, groups, [
        "let g = item;",
        ...sums,
        `for (var k = 0u; k < ${chunks}u; k++) {`,
        `    let w = k * ${groups}u + g;`,
        ...terms.map((_, t) => `    sum${t} += scratch[${partials}u + w * ${count}u + ${t}u];`),
        "}",
        ...terms.map((_, t) => `scratch[${stats}u + g * ${count}u + ${t}u] = sum${t};`)
    ], maxWorkgroups, input0);
    return [partial, combine];
}

// The pass that sums the chunks of the groups: a workgroup per group and chunk, the partial sums
// (or, of one chunk, the sums) into scratch[into + (chunk * groups + g) * terms + t].
function chunkPass(layout, inputCount, { sums, add, element, terms, into, input0 }, maxWorkgroups) {
    const { groups, size, chunks } = layout;
    const count = terms.length;
    const items = groups * chunks;
    const gridX = Math.max(1, Math.min(items, maxWorkgroups));
    const head = [`@compute @workgroup_size(${WORKGROUP})`, "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {", ...usesOf(namesOf(inputCount))];
    return groupPass(inputCount, [`var<workgroup> partial: array<f32, ${WORKGROUP * count}>;`], head, [
        `let w = group.x + group.y * ${gridX}u;`,
        `let valid = w < ${items}u;`,
        `let g = w % ${groups}u;`,
        `let k = w / ${groups}u;`,
        ...sums,
        "if (valid) {",
        `    let base = ${layout.base};`,
        `    let end = min((k + 1u) * ${CHUNK}u, ${size}u);`,
        `    for (var e = k * ${CHUNK}u + local.x; e < end; e += ${WORKGROUP}u) {`,
        ...[...element, ...add].map((line) => `        ${line}`),
        "    }",
        "}",
        ...terms.map((_, t) => `partial[local.x * ${count}u + ${t}u] = sum${t};`),
        "workgroupBarrier();",
        `for (var width = ${WORKGROUP / 2}u; width > 0u; width = width / 2u) {`,
        "    if (local.x < width) {",
        ...terms.map((_, t) => `        partial[local.x * ${count}u + ${t}u] += partial[(local.x + width) * ${count}u + ${t}u];`),
        "    }",
        "    workgroupBarrier();",
        "}",
        "if (valid && local.x == 0u) {",
        ...terms.map((_, t) => `    scratch[${into}u + w * ${count}u + ${t}u] = partial[${t}u];`),
        "}"
    ], [gridX, Math.ceil(items / gridX), 1], items, input0);
}

// The same of groups that are columns (columnsOf()): a workgroup per block of columns and chunk
// of rows, each invocation a column along every rows-th row, the rows' sums added in a tree.
function columnPass(layout, inputCount, { sums, add, element, terms, into, input0 }, maxWorkgroups) {
    const { groups, size } = layout;
    const { columns, rows, chunkRows, blocks, chunks } = layout.columns;
    const count = terms.length;
    const items = blocks * chunks;
    const gridX = Math.max(1, Math.min(items, maxWorkgroups));
    const head = [`@compute @workgroup_size(${WORKGROUP})`, "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {", ...usesOf(namesOf(inputCount))];
    return groupPass(inputCount, [`var<workgroup> partial: array<f32, ${WORKGROUP * count}>;`], head, [
        `let w = group.x + group.y * ${gridX}u;`,
        `let k = w / ${blocks}u;`,
        `let row = local.x / ${columns}u;`,
        `let g = (w % ${blocks}u) * ${columns}u + local.x % ${columns}u;`,
        `let valid = w < ${items}u && g < ${groups}u;`,
        ...sums,
        "if (valid) {",
        `    let base = ${layout.base};`,
        `    let end = min((k + 1u) * ${chunkRows}u, ${size}u);`,
        `    for (var e = k * ${chunkRows}u + row; e < end; e += ${rows}u) {`,
        ...[...element, ...add].map((line) => `        ${line}`),
        "    }",
        "}",
        ...terms.map((_, t) => `partial[local.x * ${count}u + ${t}u] = sum${t};`),
        "workgroupBarrier();",
        `for (var width = ${rows / 2}u; width > 0u; width = width / 2u) {`,
        "    if (row < width) {",
        ...terms.map((_, t) => `        partial[local.x * ${count}u + ${t}u] += partial[(local.x + width * ${columns}u) * ${count}u + ${t}u];`),
        "    }",
        "    workgroupBarrier();",
        "}",
        "if (valid && row == 0u) {",
        ...terms.map((_, t) => `    scratch[${into}u + (k * ${groups}u + g) * ${count}u + ${t}u] = partial[local.x * ${count}u + ${t}u];`),
        "}"
    ], [gridX, Math.ceil(items / gridX), 1], items, input0);
}
