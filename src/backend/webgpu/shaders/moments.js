// The mean and the squared distances from it of each group of a reduction, in one pass over x:
// Welford's running count, mean and sum of squared distances (M2) for each invocation's elements,
// merged as Chan's formula merges two parts (count n = na + nb, delta = mean b - mean a, mean a +
// delta * nb / n, M2 a + M2 b + delta^2 * na * nb / n), in the workgroup's tree and then across
// chunks. Two passes (the sums, then the squared distances from their mean) read x twice; this
// keeps their accuracy where the mean of the squares less the square of the mean would cancel.
// The groups are walked as groupSums() walks them (groups.js): by workgroups of columns, or a
// workgroup a group and chunk. Leaves what statisticsPasses() of normalize.js did: each group's
// sum at scratch[g], its M2 at scratch[groups + g]; partial moments at scratch[partials ...]. Or,
// where the device has a fence of its scope, in one pass (momentsOnePass()): the last workgroup of
// each block of groups to finish merges the chunks' moments (last-workgroup.js) and writes the
// groups' results.

import { usesOf, WORKGROUP } from "../wgsl/index.js";
import { CHUNK, F32_INPUT, groupPass, namesOf } from "./groups.js";
import { keepPartial, LAST_FLAG, lastAdds, levelsOf, partialAt } from "./last-workgroup.js";

// WGSL that merges the moments of `b` into `a`, each { n, mean, m2 } of expressions that can be
// assigned (a) or read (b).
const merge = (a, b) => [
    "{",
    `    let nb = ${b.n};`,
    "    if (nb > 0.0) {",
    `        let na = ${a.n};`,
    "        let total = na + nb;",
    `        let delta = ${b.mean} - ${a.mean};`,
    `        ${a.mean} = ${a.mean} + delta * nb / total;`,
    `        ${a.m2} = ${a.m2} + ${b.m2} + delta * delta * na * nb / total;`,
    `        ${a.n} = total;`,
    "    }",
    "}"
];

// The running moments each invocation keeps side by side.
const LANES = [0, 1, 2, 3];

// The workgroup memory of both passes' trees.
const SHARES = ["shareN", "shareMean", "shareM2"].map((name) => `var<workgroup> ${name}: array<f32, ${WORKGROUP}>;`);

// WGSL that merges the invocations' moments (n, mean, m2) in a tree: `across` groups side by
// side, each of `down` invocations (`row`, local.x / across), into the first row's.
const tree = (across, down) => [
    "shareN[local.x] = n;",
    "shareMean[local.x] = mean;",
    "shareM2[local.x] = m2;",
    "workgroupBarrier();",
    `for (var width = ${down / 2}u; width > 0u; width = width / 2u) {`,
    "    if (row < width) {",
    ...merge(shared("local.x"), shared(`local.x + width * ${across}u`)).map((line) => `        ${line}`),
    "    }",
    "    workgroupBarrier();",
    "}"
];

const shared = (index) => ({ "n": `shareN[${index}]`, "mean": `shareMean[${index}]`, "m2": `shareM2[${index}]` });
const stored = (at) => ({ "n": `scratch[${at}]`, "mean": `scratch[${at} + 1u]`, "m2": `scratch[${at} + 2u]` });

// The lines that store a group's moments, `from` ({ n, mean, m2 }), as statisticsPasses() left
// its sums, or as a chunk's partial moments.
const keep = (from, group, { groups, stats, into }) => (into === null
    ? [`scratch[${stats}u + ${group}] = ${from.n} * ${from.mean};`, `scratch[${stats}u + ${groups}u + ${group}] = ${from.m2};`]
    : [`scratch[${into}] = ${from.n};`, `scratch[${into} + 1u] = ${from.mean};`, `scratch[${into} + 2u] = ${from.m2};`]);

// How a workgroup walks the groups' elements: `across` groups side by side (columns), each along
// every `down`th element; `blocks` of groups, chunks of `chunkLength` elements; and the head of
// main().
function walkOf(layout, inputCount, maxWorkgroups) {
    const { groups, columns } = layout;
    const [across, down, blocks, chunkLength] = columns === null ? [1, WORKGROUP, groups, CHUNK] : [columns.columns, columns.rows, columns.blocks, columns.chunkRows];
    const items = blocks * layout.chunks;
    const gridX = Math.max(1, Math.min(items, maxWorkgroups));
    const head = [`@compute @workgroup_size(${WORKGROUP})`, "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {", ...usesOf(namesOf(inputCount))];
    return { across, down, blocks, chunkLength, items, gridX, head, "workgroups": [gridX, Math.ceil(items / gridX), 1] };
}

// The lines of main() that find each invocation's group g and chunk k, its moments of the chunk's
// elements, and the workgroup's tree, which leaves each group's in its first row's share.
function chunkMoments(layout, { across, down, blocks, chunkLength, items, gridX }, input0) {
    const { groups, size } = layout;
    return [
        `let w = group.x + group.y * ${gridX}u;`,
        `let k = w / ${blocks}u;`,
        `let row = local.x / ${across}u;`,
        `let g = (w % ${blocks}u) * ${across}u + local.x % ${across}u;`,
        `let valid = w < ${items}u && g < ${groups}u;`,
        ...LANES.flatMap((lane) => [`var n${lane} = 0.0;`, `var mean${lane} = 0.0;`, `var m2${lane} = 0.0;`]),
        "if (valid) {",
        `    let base = ${layout.base};`,
        `    let end = min((k + 1u) * ${chunkLength}u, ${size}u);`,
        // LANES running moments, each of every LANES-th element, so that their divisions overlap.
        `    for (var first = k * ${chunkLength}u + row; first < end; first += ${LANES.length * down}u) {`,
        ...LANES.flatMap((lane) => [
            `        let e${lane} = first + ${lane * down}u;`,
            `        if (e${lane} < end) {`,
            `            let e = e${lane};`,
            `            let value = ${input0.read(`base + ${layout.element}`)};`,
            `            n${lane} += 1.0;`,
            `            let delta = value - mean${lane};`,
            `            mean${lane} += delta / n${lane};`,
            `            m2${lane} += delta * (value - mean${lane});`,
            "        }"
        ]),
        "    }",
        "}",
        "var n = n0;",
        "var mean = mean0;",
        "var m2 = m20;",
        ...LANES.slice(1).flatMap((lane) => merge({ "n": "n", "mean": "mean", "m2": "m2" }, { "n": `n${lane}`, "mean": `mean${lane}`, "m2": `m2${lane}` })),
        ...tree(across, down)
    ];
}

/** The passes of each group's moments of input0, where its groups are not small (see above). */
export function momentsPasses(layout, inputCount, { stats, partials, input0 = F32_INPUT }, maxWorkgroups) {
    const { groups, chunks } = layout;
    const walk = walkOf(layout, inputCount, maxWorkgroups);
    const { head, items } = walk;
    const into = chunks === 1 ? null : `${partials}u + (k * ${groups}u + g) * 3u`;
    const partial = groupPass(inputCount, SHARES, head, [
        ...chunkMoments(layout, walk, input0),
        "if (valid && row == 0u) {",
        ...keep(shared("local.x"), "g", { groups, stats, into }).map((line) => `    ${line}`),
        "}"
    ], walk.workgroups, items, input0);
    if (chunks === 1) {
        return [partial];
    }
    // A workgroup a group: each invocation merges a chunk or a few, then the tree; one invocation
    // a group merging every chunk in turn took longer than the pass over x.
    const gridG = Math.max(1, Math.min(groups, maxWorkgroups));
    const combine = groupPass(inputCount, SHARES, head, [
        `let g = group.x + group.y * ${gridG}u;`,
        "let row = local.x;",
        `let valid = g < ${groups}u;`,
        "var n = 0.0;",
        "var mean = 0.0;",
        "var m2 = 0.0;",
        "if (valid) {",
        `    for (var k = local.x; k < ${chunks}u; k += ${WORKGROUP}u) {`,
        ...merge({ "n": "n", "mean": "mean", "m2": "m2" }, stored(`${partials}u + (k * ${groups}u + g) * 3u`)).map((line) => `        ${line}`),
        "    }",
        "}",
        ...tree(1, WORKGROUP),
        "if (valid && local.x == 0u) {",
        ...keep(shared("0u"), "g", { groups, stats, "into": null }).map((line) => `    ${line}`),
        "}"
    ], [gridG, Math.ceil(groups / gridG), 1], groups, input0);
    return [partial, combine];
}

/**
 * Each group's moments of input0 in one pass, where its groups are not small and the device has a
 * fence of its scope: `finish(from, g)` gives the lines that write group g's results from its
 * moments ({ n, mean, m2 }), run once a group. Of one chunk a group, by the workgroup of its block;
 * else by the last of its block's workgroups to finish (last-workgroup.js), which merges the chunks'
 * moments (stored as atomics, three a chunk and group) a chunk every `down`th invocation of a
 * group, then in its tree. Binds as groupPass() does, with the counters where there are chunks, and
 * `outputs` results. Returns { passes, scratch, constants }, as a kernel's build.
 */
export function momentsOnePass(layout, inputCount, { input0 = F32_INPUT, finish, outputs = 1 }, maxWorkgroups) {
    const { groups, chunks } = layout;
    const walk = walkOf(layout, inputCount, maxWorkgroups);
    const { head, items, blocks, down, across } = walk;
    const own = shared("local.x");
    const ours = `row == 0u && g < ${groups}u`;
    const lines = [...chunkMoments(layout, walk, input0), "if (valid && row == 0u) {"];
    if (chunks === 1) {
        lines.push(...finish(own, "g").map((line) => `    ${line}`), "}");
        // Scratch memory that the pass binds and does not use.
        return { "passes": [groupPass(inputCount, SHARES, head, lines, walk.workgroups, items, input0, false, outputs)], "scratch": 4, "constants": [] };
    }
    const at = (chunk) => `((${chunk}) * ${groups}u + g) * 3u`;
    const kept = (chunk) => [keepPartial(at(chunk), own.n, "f32"), keepPartial(`${at(chunk)} + 1u`, own.mean, "f32"), keepPartial(`${at(chunk)} + 2u`, own.m2, "f32")];
    const chunkAt = (from) => ({ "n": partialAt(from, "f32"), "mean": partialAt(`${from} + 1u`, "f32"), "m2": partialAt(`${from} + 2u`, "f32") });
    lines.push(
        ...kept("k").map((line) => `    ${line}`),
        "}",
        ...lastAdds({ "block": `w % ${blocks}u`, "counts": `w < ${items}u`, "chunk": "k", chunks, down }, {
            "merge": (from, length) => [
                "n = 0.0;",
                "mean = 0.0;",
                "m2 = 0.0;",
                `if (g < ${groups}u) {`,
                `    for (var p = ${from} + row; p < ${from} + ${length}; p += ${down}u) {`,
                ...merge({ "n": "n", "mean": "mean", "m2": "m2" }, chunkAt(at("p"))).map((line) => `        ${line}`),
                "    }",
                "}",
                ...tree(across, down)
            ],
            "keep": (chunk) => [`if (${ours}) {`, ...kept(chunk).map((line) => `    ${line}`), "}"],
            "finish": () => [`if (${ours}) {`, ...finish(own, "g").map((line) => `    ${line}`), "}"]
        }).map((line) => line.slice(4))
    );
    const levels = levelsOf(blocks, chunks, down);
    return {
        "passes": [groupPass(inputCount, [...SHARES, LAST_FLAG], head, lines, walk.workgroups, items, input0, true, outputs)],
        "scratch": 12 * levels.chunks * groups,
        "constants": [levels.counters]
    };
}
