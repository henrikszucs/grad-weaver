// Reductions with few results, each a long sum: split into chunks that a workgroup each adds
// up, then combined. Kernel selection prefers them by cost where that pays (splitPays).

import { gridFor, Shader, WORKGROUP, ZERO } from "../wgsl/index.js";
import { finishOf, reductionGeometry, smallestOf } from "./reduce.js";

// A reduction with few results, each a long sum (the gradient of a bias per channel, or a sum of
// everything), gives reduceShader few workgroups: most of a GPU would idle. Split instead: each
// result's elements are cut into chunks, a workgroup sums each chunk into the kernel's scratch
// memory, and a second dispatch combines the chunks of each result. The workgroups of one chunk
// of every result run side by side, which read neighbouring memory where the results are
// channels.
const SPLIT_CHUNK = 4096;
const SPLIT_RESULTS = 256;

// True if splitting a reduction pays: few results, of more than one chunk each.
export function splitPays(node) {
    const { results, count } = reductionGeometry(node.inputs[0].shape, node.attrs.axes);
    return results < SPLIT_RESULTS && count > SPLIT_CHUNK;
}

// reduceSum, reduceMean and reduceMax, split (see above). Returns { passes, scratch }; every pass
// binds the input, the scratch memory (the partial results, in the type they are calculated in),
// then the result.
export function reduceSplitShader(node, target) {
    const shader = new Shader(target);
    const [x] = node.inputs;
    const { dtype } = node.output;
    const { results, count, base, offset } = reductionGeometry(x.shape, node.attrs.axes);
    const type = shader.computeOf(dtype);
    const max = node.op === "reduceMax";
    const combine = max ? (a, b) => shader.max(a, b, type) : (a, b) => `${a} + ${b}`;
    const finish = finishOf(node.op, count);
    // What a result is with no elements: the largest of nothing is the smallest value, a sum of
    // nothing is 0 (and a mean of nothing NaN, see finishOf()).
    const empty = max ? smallestOf(dtype, type) : ZERO[type];
    const chunks = Math.ceil(count / SPLIT_CHUNK);
    const items = results * chunks;
    const gridX = Math.max(1, Math.min(items, shader.maxWorkgroups));
    const declarations = [
        `@group(0) @binding(0) var<storage, read> input0: array<${shader.layout(x.dtype).storage}>;`,
        `@group(0) @binding(1) var<storage, read_write> scratch: array<${type}>;`,
        `@group(0) @binding(2) var<storage, read_write> output0: array<${shader.layout(dtype).storage}>;`
    ];
    const uses = ["_ = arrayLength(&input0);", "_ = arrayLength(&scratch);", "_ = arrayLength(&output0);"].map((line) => `    ${line}`);
    const partial = [
        ...declarations,
        "",
        `var<workgroup> partial: array<${type}, ${WORKGROUP}>;`,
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
        `            let x = ${shader.load(`input0[base + ${offset}]`, x.dtype)};`,
        `            sum = ${combine("sum", shader.widen("x", x.dtype, type))};`,
        "        }",
        "    }",
        "    partial[local.x] = sum;",
        "    workgroupBarrier();",
        `    for (var width = ${WORKGROUP / 2}u; width > 0u; width = width / 2u) {`,
        "        if (local.x < width) {",
        `            partial[local.x] = ${combine("partial[local.x]", "partial[local.x + width]")};`,
        "        }",
        "        workgroupBarrier();",
        "    }",
        "    if (valid && local.x == 0u) {",
        "        scratch[w] = partial[0];",
        "    }",
        "}"
    ];
    const grid = gridFor(results, WORKGROUP, shader.maxWorkgroups);
    const combined = [
        ...declarations,
        "",
        `@compute @workgroup_size(${WORKGROUP})`,
        "fn main(@builtin(global_invocation_id) id: vec3u) {",
        ...uses,
        `    let o = id.x + id.y * ${grid.stride}u;`,
        `    if (o >= ${results}u) {`,
        "        return;",
        "    }",
        // Without elements there are no chunks, and nothing in the scratch memory to start from.
        `    var sum = ${chunks === 0 ? empty : "scratch[o]"};`,
        `    for (var k = 1u; k < ${chunks}u; k++) {`,
        `        sum = ${combine("sum", `scratch[k * ${results}u + o]`)};`,
        "    }",
        `    output0[o] = ${shader.store(shader.round(finish("sum"), dtype), dtype)};`,
        "}"
    ];
    // Both shaders use the same helpers; each gets the ones the shader object collected.
    return {
        "passes": [
            { "source": shader.source(partial), "workgroups": [gridX, Math.ceil(items / gridX), 1], "count": items },
            { "source": shader.source(combined), "workgroups": grid.workgroups, "count": results }
        ],
        // At least one element, so that the passes have scratch memory to bind even with no
        // chunks (the plan allocates none for 0 bytes).
        "scratch": 4 * Math.max(items, 1)
    };
}
