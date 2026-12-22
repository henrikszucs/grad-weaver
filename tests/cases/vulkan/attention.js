// Vulkan cases: attention and attentionGrad of bfloat16 and float16 sequences on the matrix units
// (src/backend/vulkan/kernels/attention-matrices.js, attention-grad-matrices.js,
// attention-keys-matrices.js), and of float32 by tiles (attention-tiles.js, attention-grad-tiles.js,
// attention-keys-tiles.js), against float32's in the interpreter of the same values: heads of
// 16, 32 and 64 numbers, keys and values of other sizes, steps and positions of other lengths and
// not of the kernels' blocks, the causal mask, masks that broadcast, and a step that sees nothing
// (which weighs every value alike). Each result within a rounding of the dtype of the largest:
// the kernels round the weights and the scores' gradients to it for the matrix units. Skipped
// where the device has no such matrices. Run in Node by tests/vulkan/vulkan-attention.test.js, and
// on "cuda" by tests/cuda/cuda-attention.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { run } from "../../../src/core/runtime/interpreter.js";
import { Executable } from "../../../src/core/runtime/executable/index.js";
import { Tensor, VALUES } from "../../../src/core/tensor/index.js";
import { caseList, check, gpuBackend, newGraph, skipCase } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";
import { attentionGradTilesTake } from "../../../src/backend/webgpu/shaders/attention-grad-tiles.js";
import { attentionTilesTake } from "../../../src/backend/webgpu/shaders/attention-tiles.js";

export const { cases, add } = caseList();

// [batch, steps, positions, heads, keyDim, valueDim, causal, the mask's shape]: lengths of whole
// blocks of 64 (whose bounds the kernels do not check), causal too, and steps and positions of
// which one is.
const SHAPES = [
    [2, 70, 70, 3, 64, 64, true, [1, 1, 1, 1]],
    [1, 128, 128, 2, 32, 16, false, [1, 1, 1, 128]],
    [1, 128, 128, 2, 64, 64, true, [1, 1, 1, 1]],
    [1, 64, 100, 2, 16, 16, false, [1, 1, 64, 100]],
    [1, 100, 64, 2, 16, 16, false, [1, 1, 1, 64]],
    [2, 40, 50, 2, 16, 32, false, [2, 1, 40, 50]],
    [2, 40, 40, 2, 16, 32, true, [2, 1, 40, 40]]
];

const size = (shape) => shape.reduce((a, b) => a * b, 1);
const numbers = (count, seed) => Array.from({ "length": count }, (_, k) => Math.sin(k * 0.37 + seed) / 2);

// The feeds of a case: sequences, an output and its gradient, and a mask that hides every 7th
// pair and, where it has the steps, every position of the second sample's step 5; one without
// the steps shows every pair, or hides every one where the case says `false` after its shape.
function feedsOf([batch, steps, positions, heads, keyDim, valueDim, , maskShape, shown = true], dtype) {
    const shapes = { "q": [batch, steps, heads, keyDim], "k": [batch, positions, heads, keyDim], "v": [batch, positions, heads, valueDim], "o": [batch, steps, heads, valueDim], "g": [batch, steps, heads, valueDim] };
    const mask = Array.from({ "length": size(maskShape) }, (_, k) => (maskShape[2] > 1 ? Number(k % 7 !== 3) : Number(shown)));
    if (maskShape[2] > 1) {
        mask.fill(0, (steps + 5) * positions, (steps + 6) * positions);
    }
    const feeds = { "m": new Tensor(mask, maskShape, { "dtype": "bool" }) };
    Object.entries(shapes).forEach(([name, shape], k) => {
        feeds[name] = new Tensor(numbers(size(shape), k + 1), shape, { dtype });
    });
    return { shapes, feeds };
}

// The op (attention or attentionGrad) of a case on the device in `dtype`, and in the interpreter
// in float32 of the same values, compared: within `tolerance` of the largest result, or for
// attention of the largest value (a result is a mean of them, whose rounded weights err by as
// much, however small the mean).
async function compareOp(device, op, shape, dtype, tolerance, kernel = `${gpuBackend.name}.${op}.${dtype}Matrices`) {
    const { shapes, "feeds": all } = feedsOf(shape, dtype);
    // attention has no output and gradient among its inputs.
    const feeds = Object.fromEntries(Object.entries(all).filter(([name]) => op === "attentionGrad" || !["o", "g"].includes(name)));
    const build = (as) => {
        const { graph, ops } = newGraph();
        const input = (name) => (as === dtype ? ops.input(name, shapes[name], dtype) : ops.cast(ops.input(name, shapes[name], dtype), as));
        const sequences = [input("q"), input("k"), input("v"), ops.input("m", shape[7], "bool")];
        const fetch = op === "attention" ? ops.attention(...sequences, shape[6]) : ops.attentionGrad(...sequences, input("o"), input("g"), shape[6]);
        return { graph, fetch };
    };
    const wide = build("float32");
    const [expected] = run(wide.graph, { feeds, "fetches": [wide.fetch] });
    const narrow = build(dtype);
    const executable = new Executable(narrow.graph, { "fetches": [narrow.fetch] }, { "backend": gpuBackend.name, device, "kernels": { [op]: kernel } });
    try {
        const [actual] = await executable.run({ feeds });
        const [e, got] = [expected[VALUES], actual[VALUES]];
        const values = op === "attention" ? Array.from(feeds.v[VALUES]) : [];
        const largest = [...e, ...values].reduce((most, value) => Math.max(most, Math.abs(value)), 0);
        const worst = e.reduce((most, value, k) => Math.max(most, Math.abs(got[k] - value)), 0);
        check(worst <= tolerance * largest, `${op} of ${dtype} [${shape.slice(0, 6)}] causal ${shape[6]}: ${worst} from float32's, more than ${tolerance} of ${largest}`);
        actual.dispose();
    } finally {
        executable.dispose();
        expected.dispose();
        Object.values(all).forEach((tensor) => tensor.dispose());
    }
}

// On a device of the backend the runner names, opened with matrices of `dtype`.
const withMatrices = (dtype, test) => onResource({ "backend": gpuBackend.name, "options": {} }, (resource) => {
    const { device } = getResource(resource);
    if (!device.target[dtype === "float16" ? "cooperativeMatrix" : "bfloat16Matrix"]) {
        skipCase(`${device.name} has no cooperative matrices of ${dtype}`);
    }
    return test(device);
});

// Within a rounding of the largest result: 2^-8 of bfloat16's, 2^-10 of float16's (the weights and
// the scores' gradients are rounded to it, then summed).
for (const [dtype, tolerance] of [["bfloat16", 2 ** -7], ["float16", 2 ** -10]]) {
    for (const op of ["attention", "attentionGrad"]) {
        add(`${op} of ${dtype} on the matrix units: heads of 16 to 64, the causal mask and masks, a step that sees nothing, as float32's`, () => withMatrices(dtype, async (device) => {
            for (const shape of SHAPES) {
                await compareOp(device, op, shape, dtype, tolerance);
            }
        }));
    }
}

// A node of `op` of a case's shape, as a kernel's take sees it.
const nodeOf = (op, [batch, steps, positions, heads, keyDim, valueDim, causal, maskShape]) => ({
    op,
    "attrs": { causal },
    "inputs": [[batch, steps, heads, keyDim], [batch, positions, heads, keyDim], [batch, positions, heads, valueDim], maskShape].map((shape, k) => ({ shape, "dtype": k === 3 ? "bool" : "float32" }))
});

// float32 by tiles, of the shapes the device takes (lavapipe's 32 KB of workgroup memory take heads
// of 32 alone), within float32's rounding (2^-16 of the largest), as the general kernels.
const tiled = (op, shapes, takes) => () => onResource({ "backend": gpuBackend.name, "options": {} }, async (resource) => {
    const { device } = getResource(resource);
    const taken = shapes.filter((shape) => takes(nodeOf(op, shape), device));
    if (taken.length === 0) {
        skipCase(`${device.name} takes none of the shapes: subgroups of ${device.target.subgroupSize}, ${device.target.sharedPerBlock} bytes of workgroup memory`);
    }
    for (const shape of taken) {
        await compareOp(device, op, shape, "float32", 2 ** -16, `${gpuBackend.name}.${op}.tiles`);
    }
});

// attention: keys of 4 to 64 numbers and values of 32 and 64, steps and positions not of the
// kernel's 64 and 32, more steps than positions, the causal mask and masks, a step that sees
// nothing, and a mask of one value that hides every position.
const TILED = [
    [2, 70, 70, 3, 64, 64, true, [1, 1, 1, 1]],
    [1, 128, 128, 2, 32, 32, false, [1, 1, 1, 128]],
    [2, 40, 50, 2, 16, 32, false, [2, 1, 40, 50]],
    [2, 40, 40, 2, 4, 64, true, [2, 1, 40, 40]],
    [1, 100, 64, 2, 20, 32, true, [1, 1, 1, 64]],
    [2, 64, 100, 3, 64, 64, false, [2, 1, 64, 100]],
    [2, 50, 70, 2, 32, 64, true, [1, 1, 1, 1], false]
];
add("attention of float32 by tiles: keys of 4 to 64, values of 32 and 64, the causal mask and masks, a step that sees nothing, as the interpreter's", tiled("attention", TILED, attentionTilesTake));

// attentionGrad: keys and values of 32 and 64, whole blocks of 32 (whose bounds the passes do not
// check) and not, more steps than positions and fewer, the causal mask with a mask of one value
// (the third pass's walk from the block's first position) and with others (from the first step),
// a step that sees nothing, and a mask of one value that hides every position.
const GRAD_TILED = [
    [2, 70, 70, 3, 64, 64, true, [1, 1, 1, 1]],
    [1, 96, 96, 2, 32, 32, true, [1, 1, 1, 1]],
    [1, 128, 128, 2, 32, 32, false, [1, 1, 1, 128]],
    [2, 40, 50, 2, 32, 32, false, [2, 1, 40, 50]],
    [2, 40, 40, 2, 32, 32, true, [2, 1, 40, 40]],
    [1, 100, 64, 2, 32, 32, true, [1, 1, 1, 64]],
    [2, 64, 100, 3, 64, 32, false, [2, 1, 64, 100]],
    [2, 50, 70, 2, 32, 64, true, [1, 1, 1, 1], false],
    [2, 50, 70, 2, 32, 32, false, [1, 1, 1, 1], false]
];
add("attentionGrad of float32 by tiles: keys and values of 32 and 64, the causal mask and masks, a step that sees nothing, as the interpreter's", tiled("attentionGrad", GRAD_TILED, attentionGradTilesTake));
