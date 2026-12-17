// Split sums in one pass (docs/plans/done/2026-12-17-rest-of-the-gap.md, Part 1): where a device has a
// fence of its scope (a "vulkan" or "cuda" target's `deviceFence`; WebGPU's have none), the
// workgroups that sum the chunks of a block of results store their partial sums as atomics and
// count themselves in at the block's counter, and the last of them to count adds the partial sums
// up and writes the results, where a second dispatch did. As CUDA's grid synchronization (of its
// cooperative groups) orders a block's work: a barrier of storage memory after the invocations'
// stores, then the first invocation fences and counts; where it is the last, it fences again
// before a barrier, after which the invocations read the partial sums, as atomics too, past the
// caches of the multiprocessors. A fence of every invocation before the count cost about 0.5 us a
// kernel on "cuda". The last's invocations each read a few chunks of a result in turn, each read
// waiting for the GPU's L2 cache: so where there are more chunks than FAN_IN times a result's
// invocations, they are added up in two levels, each FAN_IN chunks by the last of their
// workgroups to finish (as the others still run), into a chunk of their own after the others, and
// those by the last of them. One level of 256 chunks of 64 channels (ResNet-50's first batch
// normalizations) took 55 us where two passes took 43, on "vulkan"; two levels 39. The chunks are
// added up in a fixed order, whichever workgroups are last: the results are the same from run to
// run. The last resets its counters to 0 for the next dispatch: they are the kernel's own memory,
// zeros when the plan makes it (a constant written by the kernel).

// The chunks of a result each invocation adds up at a level, at most (8 measured no better).
const FAN_IN = 4;

/**
 * True if a split sum of values calculated in WGSL type `type`, whose one pass saves `saved`
 * dispatches, takes one pass on a device of `target`: the partial sums fit an atomic<u32>, and it
 * saves as many as the target's `onePassSaves` (1 where it is not said). "cuda" says 2: a launch
 * in its CUDA graph costs about 1 µs, and the sums of one pass took longer on the GPU than their two
 * passes (GPT-2's bfloat16 step about 0.25 ms slower), where the variance's, which saves two, gains.
 */
export const onePass = (target, type, saved = 1) => target.deviceFence === true && saved >= (target.onePassSaves ?? 1) && ["f32", "i32", "u32"].includes(type);

/** The bindings `first` and `first + 1`: the counters, then the partial sums (as their bits). */
export const lastBindings = (first) => [
    `@group(0) @binding(${first}) var<storage, read_write> counters: array<atomic<u32>>;`,
    `@group(0) @binding(${first + 1}) var<storage, read_write> scratch: array<atomic<u32>>;`
];

/** The workgroup memory of the flag that says a workgroup is the last. */
export const LAST_FLAG = "var<workgroup> last: u32;";

/** A statement that stores a partial sum (`value`, of `type`) at scratch[at]. */
export const keepPartial = (at, value, type) => `atomicStore(&scratch[${at}], ${type === "u32" ? value : `bitcast<u32>(${value})`});`;

/** An expression of the partial sum at scratch[at], of `type`. */
export const partialAt = (at, type) => (type === "u32" ? `atomicLoad(&scratch[${at}])` : `bitcast<${type}>(atomicLoad(&scratch[${at}]))`);

// The chunks of the first level a chunk of the second adds up, where a result has `down` invocations.
const fanIn = (down) => FAN_IN * down;

/**
 * How `chunks` chunks of each of `blocks` blocks are added up, where a result has `down`
 * invocations: { chunks, counters }, the chunks the partial sums take (the first level's, then
 * the second's), and the counters, zeros (passesKernel() binds the kernel's own constant).
 */
export function levelsOf(blocks, chunks, down) {
    const second = chunks > fanIn(down) ? Math.ceil(chunks / fanIn(down)) : 0;
    const counters = blocks * (second > 0 ? second + 1 : 1);
    return { "chunks": chunks + second, "counters": { "values": new Uint32Array(counters), "dtype": "uint32", "written": true } };
}

const indent = (lines) => lines.map((line) => `    ${line}`);

// Lines that count the workgroup in at counters[at] (an expression), the last of `of` (one) setting
// the flag, where `counts` holds; then, where it is set, after a fence, `lines`.
const countIn = (at, of, counts, lines) => [
    "storageBarrier();",
    "if (local.x == 0u) {",
    "    var isLast = 0u;",
    `    if (${counts}) {`,
    "        deviceFence();",
    `        isLast = select(0u, 1u, atomicAdd(&counters[${at}], 1u) == ${of} - 1u);`,
    "        if (isLast == 1u) {",
    "            deviceFence();",
    "        }",
    "    }",
    "    last = isLast;",
    "}",
    "storageBarrier();",
    "if (last == 1u) {",
    "    deviceFence();",
    ...indent(lines),
    "    if (local.x == 0u) {",
    `        atomicStore(&counters[${at}], 0u);`,
    "    }",
    "}"
];

/**
 * The lines of main() after a workgroup's partial sums of chunk `chunk` (an expression) are stored:
 * it counts itself in at its block's counter (`block`, an expression; where `counts` holds), and
 * the last of the block's `chunks` adds them up, in one level or two (levelsOf(), with `down`).
 * `merge(from, count)` gives the lines that add up the chunks [from, from + count) (expressions)
 * of the workgroup's results into its value, `keep(at)` those that store its value as chunk `at`
 * (an expression), and `finish()` those that write the results from it.
 */
export function lastAdds({ block, counts, chunk, chunks, down }, { merge, keep, finish }) {
    const second = levelsOf(1, chunks, down).chunks - chunks;
    if (second === 0) {
        return indent(countIn(block, `${chunks}u`, counts, [...merge("0u", `${chunks}u`), ...finish()]));
    }
    const fan = fanIn(down);
    // Of each block, a counter of each chunk of the second level, then the second level's.
    const base = `(${block}) * ${second + 1}u`;
    const size = `min(${fan}u, ${chunks}u - group1 * ${fan}u)`;
    return indent([
        `let group1 = (${chunk}) / ${fan}u;`,
        ...countIn(`${base} + group1`, size, counts, [
            ...merge(`group1 * ${fan}u`, size),
            ...keep(`${chunks}u + group1`),
            ...countIn(`${base} + ${second}u`, `${second}u`, "true", [...merge(`${chunks}u`, `${second}u`), ...finish()])
        ])
    ]);
}
