// Vulkan cases, step 3 of the hardening plan: attention and the reductions at shapes drawn from a
// seed (shapes.js), as the interpreter in float32 of the same values. Attention and its gradient
// in float32 and 16 bits, heads of every size (the matrix units' and others), masks and the causal
// mask; sums, means, the largest and variances along every axis, of float32 and of bfloat16 widened
// to float32 as a 16-bit model's are, long and short, through the work before them, and a mean and
// a variance of one value joined into one kernel; anchors reach each variant of their kernels,
// split sums in one level and two among them (many workgroups, run twice: their counters set back).
// A group fails where its shapes reach none of a variant. Run in Node by
// tests/vulkan/vulkan-shapes-others.test.js and on "cuda" by tests/cuda/cuda-shapes-others.test.js.

import { BATCH } from "../../../src/core/graph/batch.js";
import { caseList } from "../webgpu/checks.js";
import { drawer, onDevice, Reached, ROUNDING, sweepCase } from "./shapes.js";

export const { cases, add } = caseList();

// [dtype, steps, positions, heads, keyDim, valueDim, causal, mask: "none", "positions" or "pairs"].
const ATTENTION_ANCHORS = [
    ["float32", 33, 47, 2, 24, 16, false, "pairs"], ["float32", 64, 64, 1, 64, 64, true, "none"],
    ...["float16", "bfloat16"].flatMap((dtype) => [[dtype, 70, 70, 2, 64, 64, true, "none"], [dtype, 40, 50, 3, 16, 32, false, "pairs"], [dtype, 17, 90, 1, 32, 16, false, "positions"]])
];

add("attention and its gradient, drawn from a seed and anchored at each kernel's variants, as the interpreter", () => onDevice(async (device) => {
    const random = drawer(41, "attention");
    const reached = new Reached(`attention on ${device.name}`);
    const drawn = Array.from({ "length": 18 }, () => [
        random.pick(["float32", "float16", "bfloat16"]), random.size(1, 80), random.size(1, 80), random.size(1, 4),
        random.pick([16, 32, 48, 64, 8, 24, 80]), random.pick([16, 32, 64, 24]), random.coin(), random.pick(["none", "positions", "pairs"])
    ]);
    for (const [dtype, steps, positions, heads, keyDim, valueDim, causal, mask] of [...ATTENTION_ANCHORS, ...drawn]) {
        const maskShape = mask === "pairs" ? [BATCH, 1, steps, positions] : [BATCH, 1, 1, positions];
        const inputs = { "q": [BATCH, steps, heads, keyDim], "k": [BATCH, positions, heads, keyDim], "v": [BATCH, positions, heads, valueDim], "g": [BATCH, steps, heads, valueDim], ...(mask === "none" ? {} : { "m": maskShape }) };
        const build = (ops, { q, k, v, g, m }) => {
            // A pair is allowed where its draw is above -1 (about five in six), so that some rows see nothing.
            const allowed = m === undefined ? ops.constant(1, [], "bool") : ops.greater(m, -1);
            const output = ops.attention(q, k, v, allowed, causal);
            return [output, ops.attentionGrad(q, k, v, allowed, output, g, causal)];
        };
        const label = `attention of ${dtype}: ${steps} steps, ${positions} positions, ${heads} heads of ${keyDim} and ${valueDim}, causal ${causal}, mask ${mask}`;
        // Weights and the scores' gradients are rounded to the dtype, then summed (attention.js).
        const kernels = await sweepCase(device, { dtype, "batch": 2, inputs, build, "tolerance": 2 * ROUNDING[dtype], "alsoLargest": ["v"], label, random });
        reached.add(...kernels.filter((name) => name.startsWith("attention")));
    }
    const expected = ["attention.rows", "attentionGrad.rows"];
    for (const [dtype, feature] of [["float16", "cooperativeMatrix"], ["bfloat16", "bfloat16Matrix"]]) {
        if (device.target[feature]) {
            expected.push(`attention.${dtype}Matrices`, `attentionGrad.${dtype}Matrices`);
        }
    }
    reached.require(expected);
}));

// [dtype, batch, the rest of x's shape, the axes, through the work before them]: rows long and
// short, columns few and many, split sums in one level and two (64 columns in many chunks).
const REDUCTION_ANCHORS = [
    ["float32", 65536, [64], [0], false], ["float32", 2, [300000], [1], false], ["float32", 30000, [7], [0, 1], true],
    ["float32", 4, [9], [1], false], ["float32", 4000, [3, 3, 16], [0, 1, 2], false], ["bfloat16", 20000, [64], [0], false],
    ["bfloat16", 3, [5000], [1], true], ["float32", 9, [11], [0], true]
];

add("sums, means, the largest and variances, drawn from a seed and anchored at each kernel's variants, as the interpreter", () => onDevice(async (device) => {
    const random = drawer(43, "reductions");
    const reached = new Reached(`the reductions on ${device.name}`);
    const drawn = Array.from({ "length": 24 }, () => {
        const rest = random.coin() ? [random.size(1, 700)] : [random.size(1, 9), random.size(1, 9), random.size(1, 40)];
        const all = Array.from({ "length": rest.length + 1 }, (_, axis) => axis);
        const axes = random.pick([all, [0], all.slice(1), all.slice(0, -1)]);
        return [random.pick(["float32", "bfloat16"]), random.size(1, Math.max(1, Math.floor(400000 / rest.reduce((a, b) => a * b, 1)))), rest, axes, random.coin()];
    });
    for (const [dtype, batch, rest, axes, through] of [...REDUCTION_ANCHORS, ...drawn]) {
        const build = (ops, { x }, as) => {
            // A 16-bit model's reductions widen its values first (reduceWidened reads them as they are).
            const source = through ? ops.mul(x, 0.5) : x;
            const value = as === "float32" ? source : ops.cast(source, "float32");
            return [ops.reduceSum(value, axes), ops.reduceMax(value, axes), ops.reduceMean(value, axes, true), ops.variance(value, axes, true)];
        };
        const label = `reductions of ${dtype} [${batch}, ${rest}] over ${axes}${through ? ", through the work before them" : ""}`;
        const kernels = await sweepCase(device, { dtype, batch, "inputs": { "x": [BATCH, ...rest] }, build, "tolerance": 4 * ROUNDING.float32, label, random });
        reached.add(...kernels.filter((name) => /^(reduce|variance|statistics)/.test(name)));
    }
    reached.require(["reduceSum.generated", "reduceSum.split", "reduceSum.ofFused", "reduceMean.ofFused", "reduceMax.generated", "reduceMax.split", "variance.groups", "statistics.moments"]);
}));
