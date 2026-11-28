// Group sums, which the normalization kernels (normalize.js) are made of: the passes that add up
// terms of the elements of each group of a reduction into a kernel's scratch memory. Every pass
// of a group kernel binds its float32 inputs, its scratch memory, then its result.

import { normalizeAxes, sizeOf } from "../../../core/graph/shape.js";
import { stridesOf } from "../../../ops/reference/util.js";
import { gridFor, offsetExpression, WORKGROUP } from "../wgsl/index.js";

// Groups of a reduction over some axes of x: the elements that share their index along the
// other axes. Kernels of normalization sum terms of the elements of each group. A small group
// is summed by one invocation. A large one is cut into chunks of CHUNK elements, each summed by
// a workgroup, and a second dispatch adds up the partial sums of each group: batch
// normalization has few groups (the channels) of many elements, which one workgroup each would
// leave most of a GPU idle for. The workgroups of one chunk of every group run side by side, so
// that where the groups are channels they read neighbouring memory.
const SMALL_GROUP = 256;
const CHUNK = 4096;

// The groups of a reduction over `axes` of x: how many, their size, their chunks, and the
// offsets that find their elements.
export function groupLayout(x, axes) {
    const reduced = new Set(normalizeAxes(axes, x.shape.length));
    const strides = stridesOf(x.shape);
    const keptAxes = x.shape.map((_, axis) => axis).filter((axis) => !reduced.has(axis));
    const reducedAxes = [...reduced].sort((a, b) => a - b);
    const keptShape = keptAxes.map((axis) => x.shape[axis]);
    const reducedShape = reducedAxes.map((axis) => x.shape[axis]);
    const keptStrides = stridesOf(keptShape);
    let kept = 0;
    const size = sizeOf(reducedShape);
    return {
        "groups": sizeOf(keptShape),
        size,
        "chunks": size <= SMALL_GROUP ? 1 : Math.ceil(size / CHUNK),
        // Offset in x of the first element of group g, and of element e of a group from there.
        "base": offsetExpression("g", keptShape, keptAxes.map((axis) => strides[axis])),
        "element": offsetExpression("e", reducedShape, reducedAxes.map((axis) => strides[axis])),
        // The group of element i of x.
        "groupOf": offsetExpression("i", x.shape, x.shape.map((_, axis) => (reduced.has(axis) ? 0 : keptStrides[kept++])))
    };
}

/**
 * One dispatch of a group kernel. Every dispatch of a kernel binds the same buffers: its float32
 * inputs, the kernel's scratch memory, then its result. Each is named once in every shader, so
 * that the layout WebGPU derives from the shader has them all.
 */
function groupPass(inputCount, declarations, signature, body, workgroups, count) {
    const names = [...Array.from({ "length": inputCount }, (_, index) => `input${index}`), "scratch", "output0"];
    const lines = [
        ...Array.from({ "length": inputCount }, (_, index) => `@group(0) @binding(${index}) var<storage, read> input${index}: array<f32>;`),
        `@group(0) @binding(${inputCount}) var<storage, read_write> scratch: array<f32>;`,
        `@group(0) @binding(${inputCount + 1}) var<storage, read_write> output0: array<f32>;`,
        ...declarations,
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        `${signature} {`,
        ...names.map((name) => `    _ = arrayLength(&${name});`),
        ...body.map((line) => `    ${line}`),
        "}"
    ];
    return { "source": lines.join("\n"), workgroups, count };
}

// One invocation per item (a group, or an element), on a grid that fits the device.
export function perItem(inputCount, items, body, maxWorkgroups) {
    const grid = gridFor(items, WORKGROUP, maxWorkgroups);
    return groupPass(inputCount, [], "fn main(@builtin(global_invocation_id) id: vec3u)", [
        `let item = id.x + id.y * ${grid.stride}u;`,
        `if (item >= ${items}u) {`,
        "    return;",
        "}",
        ...body
    ], grid.workgroups, items);
}

/**
 * The passes that add up `terms` (WGSL expressions of the element at offset `at` of x, after the
 * statements `setup`, which may use its group g) over each group, into
 * scratch[stats + g * terms.length + t]. Partial sums go to scratch[partials ...].
 */
export function groupSums(layout, inputCount, { terms, setup = [], stats, partials }, maxWorkgroups) {
    const { groups, size, chunks } = layout;
    const count = terms.length;
    const sums = terms.map((_, t) => `var sum${t} = 0.0;`);
    const add = terms.map((term, t) => `sum${t} += ${term};`);
    const element = [`let at = base + ${layout.element};`, ...setup];
    if (chunks === 1) {
        return [perItem(inputCount, groups, [
            "let g = item;",
            `let base = ${layout.base};`,
            ...sums,
            `for (var e = 0u; e < ${size}u; e++) {`,
            ...[...element, ...add].map((line) => `    ${line}`),
            "}",
            ...terms.map((_, t) => `scratch[${stats}u + g * ${count}u + ${t}u] = sum${t};`)
        ], maxWorkgroups)];
    }
    const items = groups * chunks;
    const gridX = Math.max(1, Math.min(items, maxWorkgroups));
    const partial = groupPass(inputCount, [`var<workgroup> partial: array<f32, ${WORKGROUP * count}>;`], "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u)", [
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
        ...terms.map((_, t) => `    scratch[${partials}u + w * ${count}u + ${t}u] = partial[${t}u];`),
        "}"
    ], [gridX, Math.ceil(items / gridX), 1], items);
    const combine = perItem(inputCount, groups, [
        "let g = item;",
        ...sums,
        `for (var k = 0u; k < ${chunks}u; k++) {`,
        `    let w = k * ${groups}u + g;`,
        ...terms.map((_, t) => `    sum${t} += scratch[${partials}u + w * ${count}u + ${t}u];`),
        "}",
        ...terms.map((_, t) => `scratch[${stats}u + g * ${count}u + ${t}u] = sum${t};`)
    ], maxWorkgroups);
    return [partial, combine];
}
