// The kernels of attention and attentionGrad (ops/definitions/composite/attention.js and
// attention-grad.js) on the GPU, for float32, and of attentionDropout and attentionDropoutGrad,
// with attention-dropout.js, after FlashAttention: each invocation takes one row
// of one head (a step of the query, or a position of the key) and walks over the rows of the
// other sequence a tile at a time, which its workgroup loads into workgroup memory, keeping
// softmax's largest score and sum as it goes. No score or weight of every pair is stored, so
// memory grows with the sequences' length, not with its square. Rows are read as vec4s, padded
// with zeros. This file has attention, the walk over the positions (which attention-grad.js uses
// too) and the parts all passes share. A kernel is a list of passes (passesKernel() in kernels/helpers.js).

import { MASKED } from "../../../ops/definitions/composite/attention.js";
import { broadcastSteps, gridFor, Shader } from "../wgsl/index.js";
import { dropoutConstants, dropoutFunctions, kept, numbersLine } from "./attention-dropout.js";

// Invocations per workgroup: as many rows of one head of one sample.
const ROWS = 64;
// The vec4s of workgroup memory that a kernel's tiles take at most: 16 KB, WebGPU's least limit.
const TILE_VEC4S = 1024;
// MASKED as a WGSL literal (exact in f32).
export const HIDDEN = `${MASKED}.0`;

// The sizes of an attention or attentionGrad node: query [batch, steps, heads, keyDim], key
// [batch, positions, heads, keyDim], value [batch, positions, heads, valueDim]; the mask's shape,
// and the causal mask.
export function geometryOf(node) {
    const [query, key, value, mask] = node.inputs;
    const [batch, steps, heads, keyDim] = query.shape;
    return { batch, steps, heads, keyDim, "positions": key.shape[1], "valueDim": value.shape[3], "maskShape": mask.shape, "causal": node.attrs.causal };
}

/**
 * The declarations of a pass's buffers: the op's inputs `inputs` (by index, bound in this order as
 * input0, ...; bools and the step as u32), with dropout its constant (attention-dropout.js), then
 * the statistics in scratch memory (`stats`: "read", "read_write" or null for none; as vec4u with
 * dropout, whose bits follow them), then the result (unless `result` is false).
 */
export function declarations(node, inputs, stats = null, result = true) {
    const lines = inputs.map((index, position) => `@group(0) @binding(${position}) var<storage, read> input${position}: array<${node.inputs[index].dtype === "float32" ? "f32" : "u32"}>;`);
    if (node.op.startsWith("attentionDropout")) {
        lines.push(`@group(0) @binding(${lines.length}) var<storage, read> dropout: vec4u;`);
    }
    if (stats !== null) {
        lines.push(`@group(0) @binding(${lines.length}) var<storage, ${stats}> stats: array<${node.op === "attentionDropoutGrad" ? "vec4u" : "vec4f"}>;`);
    }
    if (result) {
        lines.push(`@group(0) @binding(${lines.length}) var<storage, read_write> result: array<f32>;`);
    }
    return lines;
}

// The vec4s a row of `size` numbers takes, and how many rows fit a tile of rows `width` vec4s wide.
export const vec4s = (size) => Math.ceil(size / 4);
export const tileRows = (width) => Math.min(ROWS, Math.floor(TILE_VEC4S / width));

// Where row `index` of a sequence [batch, length, heads, size] starts, for head h of sample b.
export const rowAt = (index, length, heads, size) => `((b * ${length}u + ${index}) * ${heads}u + h) * ${size}u`;

// vec4 `c` of a row of `size` numbers that starts at `at` in `buffer`, zeros past its end.
function chunk(buffer, at, c, size) {
    return `vec4f(${[0, 1, 2, 3].map((k) => (4 * c + k < size ? `${buffer}[${at} + ${4 * c + k}u]` : "0.0")).join(", ")})`;
}

const each = (size, line) => Array.from({ "length": vec4s(size) }, (_, c) => line(c));
export const indent = (lines, depth) => lines.map((line) => `${"    ".repeat(depth)}${line}`);

// Registers `${name}0`, ... that hold a row, and accumulators of a row's size.
export const registers = (name, buffer, at, size) => each(size, (c) => `let ${name}${c} = ${chunk(buffer, at, c, size)};`);
export const accumulators = (name, size) => each(size, (c) => `var ${name}${c} = vec4f(0.0);`);

// Lines that add `${chunks}0`, ... of a row of `size` numbers to `${name}0`, ..., each times `factor`.
export const addLines = (name, factor, chunks, size) => each(size, (c) => `${name}${c} += ${factor} * ${chunks(c)};`);

// Lines that set `name` to the dot product of registers and the tile row from `base`: in up to
// PARTIALS sums of their own, which the GPU adds side by side, then added up.
const PARTIALS = 4;
export function dotLines(name, register, tile, base, size) {
    const count = Math.min(PARTIALS, vec4s(size));
    const term = (c) => `dot(${register}${c}, ${tile}[${base} + ${c}u])`;
    const partial = (p) => (count === 1 ? name : `${name}${p}`);
    return [
        ...each(size, (c) => (c < count ? `var ${partial(c)} = ${term(c)};` : `${partial(c % count)} += ${term(c)};`)),
        ...(count === 1 ? [] : [`let ${name} = ${Array.from({ "length": count }, (_, p) => partial(p)).join(" + ")};`])
    ];
}

// Lines that store accumulators into `buffer` from `at`, each number divided by `divisor` or not.
export function storeLines(name, buffer, at, size, divisor = null) {
    return Array.from({ "length": size }, (_, d) => `${buffer}[${at} + ${d}u] = ${name}${Math.floor(d / 4)}.${"xyzw"[d % 4]}${divisor === null ? "" : ` / ${divisor}`};`);
}

// Lines that load row `local` of a tile of rows `width` vec4s wide from a row of `size` numbers.
export const tileLoad = (tile, buffer, at, size) => each(size, (c) => `${tile}[local * ${vec4s(size)}u + ${c}u] = ${chunk(buffer, at, c, size)};`);

// The WGSL condition that the mask (in `buffer`, bools that broadcast to [batch, heads, steps,
// positions]) lets step `step` of head h of sample b look at position `position`.
export function maskAllows(geometry, buffer, step, position) {
    const { batch, heads, steps, positions, maskShape } = geometry;
    const strides = broadcastSteps(maskShape, [batch, heads, steps, positions]);
    const terms = strides.map((stride, axis) => [stride, ["b", "h", step, position][axis]]).filter(([stride]) => stride !== 0)
        .map(([stride, name]) => (stride === 1 ? name : `${name} * ${stride}u`));
    return `${buffer}[${terms.length === 0 ? "0u" : terms.join(" + ")}] != 0u`;
}

/**
 * The shader's start, up to the invocation's row: the workgroup takes ROWS of the `rows` rows of
 * one head (h) of one sample (b), from `first`; invocation `local` takes `row`, and is `inside` if
 * there is such a row. `r` is a row to read from, also for an invocation that is not inside.
 * Returns { lines, workgroups }.
 */
export function prologue(shader, geometry, rows) {
    const parts = Math.ceil(rows / ROWS);
    const blocks = geometry.batch * geometry.heads * parts;
    const grid = gridFor(blocks, 1, shader.maxWorkgroups);
    return {
        "lines": [
            `@compute @workgroup_size(${ROWS})`,
            "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {",
            `    let block = group.x + group.y * ${grid.stride}u;`,
            `    if (block >= ${blocks}u) {`,
            "        return;",
            "    }",
            `    let h = (block / ${parts}u) % ${geometry.heads}u;`,
            `    let b = block / ${parts * geometry.heads}u;`,
            `    let first = (block % ${parts}u) * ${ROWS}u;`,
            "    let row = first + local;",
            `    let inside = row < ${rows}u;`,
            `    let r = min(row, ${Math.max(rows - 1, 0)}u);`
        ],
        "workgroups": grid.workgroups
    };
}

/**
 * Lines of the walk of a step's invocation (`row`) over the positions, a tile at a time: `tiles`
 * are [tile, buffer, size], rows of the key or the value loaded into workgroup memory, and
 * `pair` the lines for each position `j` (at `t` in the tile) that the step may look at. With the
 * causal mask, the walk ends at the workgroup's last step.
 */
export function positionsWalk(geometry, tiles, rows, mask, pair) {
    const { positions, heads, causal } = geometry;
    return indent([
        `let end = ${causal ? `min(${positions}u, first + ${ROWS}u)` : `${positions}u`};`,
        `for (var start = 0u; start < end; start += ${rows}u) {`,
        `    let count = min(${rows}u, end - start);`,
        "    workgroupBarrier();",
        "    if (local < count) {",
        `        let at = ${rowAt("start + local", positions, heads, 1)};`,
        ...tiles.flatMap(([tile, buffer, size]) => indent([`let ${tile}At = at * ${size}u;`, ...tileLoad(tile, buffer, `${tile}At`, size)], 2)),
        "    }",
        "    workgroupBarrier();",
        "    if (inside) {",
        "        for (var t = 0u; t < count; t++) {",
        "            let j = start + t;",
        ...(causal ? ["            if (j > row) {", "                break;", "            }"] : []),
        `            if (!(${maskAllows(geometry, mask, "row", "j")})) {`,
        "                continue;",
        "            }",
        ...indent(pair, 3),
        "        }",
        "    }",
        "}"
    ], 1);
}

// Lines that keep softmax's largest score and sum as each score comes, scaling down what was
// added before (`rescale`, lines run with `scale`) when a larger score comes.
export function onlineSoftmax(rescale) {
    return [
        "if (!seen) {",
        "    largest = score;",
        "    seen = true;",
        "} else if (score > largest) {",
        "    let scale = exp(largest - score);",
        "    sum *= scale;",
        ...indent(rescale, 1),
        "    largest = score;",
        "}",
        "let weight = exp(score - largest);",
        "sum += weight;"
    ];
}

// attention: each step's softmax-weighted sum of the values, its weights found as it goes; and
// attentionDropout, whose sum counts every weight, but whose values each weigh what dropout
// keeps of their weight.
export function attentionShader(node, target) {
    const geometry = geometryOf(node);
    const { batch, steps, heads, keyDim, positions, valueDim } = geometry;
    const dropout = node.op === "attentionDropout";
    const inputs = dropout ? [0, 1, 2, 3, 4] : [0, 1, 2, 3];
    const shader = new Shader(target);
    const rows = tileRows(vec4s(keyDim) + vec4s(valueDim));
    const start = prologue(shader, geometry, steps);
    const pair = [
        ...dotLines("score", "q", "keys", `t * ${vec4s(keyDim)}u`, keyDim),
        ...onlineSoftmax(each(valueDim, (c) => `acc${c} *= scale;`)),
        ...(dropout ? [`let share = ${kept("weight", "dropped(numbers, j)")};`] : []),
        ...addLines("acc", dropout ? "share" : "weight", (c) => `values[t * ${vec4s(valueDim)}u + ${c}u]`, valueDim)
    ];
    const lines = [
        ...declarations(node, inputs),
        ...(dropout ? ["", dropoutFunctions("input4")] : []),
        "",
        `var<workgroup> keys: array<vec4f, ${rows * vec4s(keyDim)}>;`,
        `var<workgroup> values: array<vec4f, ${rows * vec4s(valueDim)}>;`,
        "",
        ...start.lines,
        `    let qAt = ${rowAt("r", steps, heads, keyDim)};`,
        ...indent([...registers("q", "input0", "qAt", keyDim), ...accumulators("acc", valueDim), "var largest = 0.0;", "var sum = 0.0;", "var seen = false;"], 1),
        ...(dropout ? [`    ${numbersLine(geometry, "r")}`] : []),
        ...positionsWalk(geometry, [["keys", "input1", keyDim], ["values", "input2", valueDim]], rows, "input3", pair),
        "    if (!inside) {",
        "        return;",
        "    }",
        "    if (!seen) {",
        "        // Every position hidden: all scores are MASKED, so all weights are alike.",
        `        for (var j = 0u; j < ${positions}u; j++) {`,
        `            let vAt = ${rowAt("j", positions, heads, valueDim)};`,
        ...(dropout ? [`            let share = ${kept("1.0", "dropped(numbers, j)")};`] : []),
        ...indent(addLines("acc", dropout ? "share" : "1.0", (c) => chunk("input2", "vAt", c, valueDim), valueDim), 3),
        "        }",
        `        sum = f32(${positions});`,
        "    }",
        `    let oAt = ${rowAt("row", steps, heads, valueDim)};`,
        ...indent(storeLines("acc", "result", "oAt", valueDim, "sum"), 1),
        "}"
    ];
    const pass = { "source": shader.source(lines), "workgroups": start.workgroups, "count": batch * steps * heads, inputs, "result": true };
    return { "passes": [pass], "scratch": 0, "constants": dropout ? dropoutConstants(node) : [] };
}
