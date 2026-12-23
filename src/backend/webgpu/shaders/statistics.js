// A value's statistics as one kernel (core/compiler/statistics.js), the shaders of "webgpu",
// "vulkan" and "cuda": the mean and the variance of x over the same axes, a batch normalization's,
// from the moments of a pass over x (moments.js), where two kernels read x. Of groups that a
// workgroup or more sum (columns, or chunks of 4,096): the plan runs the two apart at other shapes.
// On a device with a fence of its scope, in one pass (momentsOnePass(): its last workgroup of a
// block merges the chunks' moments; ../../vulkan/kernels/statistics.js); without one, in two or
// three (here, for ../kernels/statistics.js): the moments of each chunk, their merge where a group
// has more than one, then each group's mean and variance.

import { perElement, shaderFor, usesOf } from "../wgsl/index.js";
import { F32_INPUT, groupLayout, groupPass, namesOf } from "./groups.js";
import { momentsPasses } from "./moments.js";

// The dtypes of x a unit takes: float32, or the bfloat16 of reduceWidened's mean and variance.
export const STATISTICS_DTYPES = new Set(["float32", "bfloat16"]);

/** x of a unit's statistics at concrete shapes, and its groups (groupLayout() of groups.js). */
export function statisticsLayout({ statistics: { mean } }, values, shapes) {
    const [input] = mean.inputs;
    const x = { "shape": shapes[input], "dtype": values[input].dtype };
    return { x, "layout": groupLayout(x, mean.attrs.axes) };
}

/**
 * The generator's joinsStatistics(unit, values, shapes, device): whether the unit's kernel takes
 * these shapes, groups that a workgroup or more sum; else the plan runs the two apart.
 */
export function joinsStatistics(unit, values, shapes) {
    const { layout } = statisticsLayout(unit, values, shapes);
    return layout.size > 0 && (layout.columns !== null || layout.chunks > 1);
}

/** x as a statistics kernel reads it, widened as it is read: float32, or bfloat16 (groups.js). */
export function statisticsInput(x, shader) {
    return x.dtype === "float32" ? F32_INPUT : { "storage": shader.layout(x.dtype).storage, "read": (at) => shader.load(`input0[${at}]`, x.dtype) };
}

/**
 * The passes of a unit's statistics on a device without the fence, at shapes that
 * joinsStatistics() takes: the moments of each group (the sum of x at scratch[g], the squared
 * distances from its mean at scratch[groups + g]), then the mean and the variance. Each pass binds
 * x, the scratch memory, then the results it writes (`outputs`: the moments' passes name the mean
 * alone, the last writes both). Returns { passes, scratch }.
 */
export function statisticsPasses(unit, values, shapes, target) {
    const { x, layout } = statisticsLayout(unit, values, shapes);
    const { groups, size, chunks } = layout;
    const input0 = statisticsInput(x, shaderFor(target));
    const moments = momentsPasses(layout, 1, { "stats": 0, "partials": 2 * groups, input0 }, target.maxWorkgroups);
    const { lines, workgroups } = perElement(groups, target.maxWorkgroups, "item", usesOf([...namesOf(1), "output1"]));
    const finish = groupPass(1, [], lines, [`output0[item] = scratch[item] / ${size}.0;`, `output1[item] = scratch[${groups}u + item] / ${size}.0;`], workgroups, groups, input0, false, 2);
    return {
        "passes": [...moments.map((pass) => ({ ...pass, "outputs": 1 })), { ...finish, "outputs": 2 }],
        "scratch": 4 * (2 * groups + (chunks > 1 ? 3 * groups * chunks : 0))
    };
}
