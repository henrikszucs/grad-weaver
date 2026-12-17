// Statistics: the mean and the variance of one value over the same axes (a batch normalization's,
// which the layer asks for as reduceMean and variance, and a bfloat16 model's rewrite makes
// reduceWidened of each), joined into one unit of two results on a device whose generator works
// both out in one pass over the value (its canJoin(); "vulkan" and "cuda": backend/vulkan/
// kernels/statistics.js): the value is read once, by one kernel, where two read it
// (docs/plans/done/2026-12-17-rest-of-the-gap.md, Part 1). The unit takes the place of whichever of the
// two comes first (the program may order the variance first): both read only the value. The plan
// runs the two apart at a batch size the kernel does not take (core/runtime/executable/units.js).

import { normalizeAxes } from "../graph/shape.js";

// The kind of a reduction of a value's statistics: "mean", "variance", or null.
function kindOf(instruction) {
    if (instruction === null || instruction.fused || instruction.passthrough) {
        return null;
    }
    if (instruction.op === "reduceMean" || instruction.op === "variance") {
        return instruction.op === "variance" ? "variance" : "mean";
    }
    return instruction.op === "reduceWidened" && ["mean", "variance"].includes(instruction.attrs.reduction) ? instruction.attrs.reduction : null;
}

// True if two reductions take the same axes of their value, and keep (or drop) them alike.
function alike(a, b, rank) {
    const axes = (instruction) => normalizeAxes(instruction.attrs.axes, rank).join(",");
    return axes(a) === axes(b) && Boolean(a.attrs.keepDims) === Boolean(b.attrs.keepDims);
}

/**
 * The fused program with each mean and a variance of the same value, axes and kept dimensions
 * joined, where `canJoin(mean, variance)` says so: { fused: true, statistics: { mean, variance },
 * members: [mean, variance], inputs: [value], outputs: [mean's, variance's], scopes } in the place
 * of the first of the two.
 */
export function joinStatistics(fused, canJoin) {
    const units = [...fused.instructions];
    const { values } = fused;
    let joined = false;
    for (let i = 0; i < units.length; i++) {
        const mean = units[i];
        if (kindOf(mean) !== "mean") {
            continue;
        }
        const [input] = mean.inputs;
        const j = units.findIndex((unit) => kindOf(unit) === "variance" && unit.inputs[0] === input && alike(mean, unit, values[input].shape.length));
        if (j < 0 || !canJoin(mean, units[j])) {
            continue;
        }
        const variance = units[j];
        units[Math.min(i, j)] = {
            "fused": true,
            "statistics": { mean, variance },
            "members": [mean, variance],
            "inputs": [input],
            "outputs": [mean.output, variance.output],
            "scopes": [...new Set([...(mean.scopes ?? []), ...(variance.scopes ?? [])])]
        };
        units[Math.max(i, j)] = null;
        joined = true;
    }
    return joined ? { ...fused, "instructions": units.filter((unit) => unit !== null) } : fused;
}
