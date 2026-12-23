// A value's statistics as one kernel (core/compiler/statistics.js): the mean and the variance of x
// over the same axes, a batch normalization's, from the moments of one pass over it
// (../../webgpu/shaders/moments.js, momentsOnePass()), each group's mean written to the first
// result and its variance to the second, where two kernels read x. On a device with a fence of
// its scope (its target's `deviceFence`), of groups that a workgroup or more sum (columns, or
// chunks of 4,096): the plan runs the two apart at other shapes (../../webgpu/shaders/
// statistics.js, which "webgpu" takes in passes of its own). As the generator's other kernels, its
// partial moments and counters are constants of its own, which it writes. The mean is Welford's,
// merged as the variance's moments are: within float32's precision of a sum divided by the count.

import { momentsOnePass } from "../../webgpu/shaders/moments.js";
import { STATISTICS_DTYPES, statisticsInput, statisticsLayout } from "../../webgpu/shaders/statistics.js";
import { shaderFor } from "../../webgpu/wgsl/index.js";
import { dispatcherOf, pipelineOf } from "./helpers.js";

export { joinsStatistics } from "../../webgpu/shaders/statistics.js";

/**
 * The generator's canJoinStatistics(mean, variance, program, device): whether `device` works out
 * a mean and a variance of one value in one kernel: results of float32, of a value of float32 or
 * bfloat16 (reduceWidened's), on a device with the fence, which binds the value, the counters, the
 * partial moments and both results.
 */
export function canJoinStatistics(mean, variance, { values }, device) {
    return device.target.deviceFence === true && STATISTICS_DTYPES.has(values[mean.inputs[0]].dtype)
        && values[mean.output].dtype === "float32" && values[variance.output].dtype === "float32" && device.maxBindings >= 5;
}

/**
 * The generator's kernel of a unit's statistics, at shapes that joinsStatistics() takes: one pass,
 * which binds x, the counters (where there are chunks), the partial moments, then the mean and the
 * variance.
 */
export function emitStatistics(unit, values, shapes, device) {
    const { x, layout } = statisticsLayout(unit, values, shapes);
    const input0 = statisticsInput(x, shaderFor(device.target));
    const finish = (from, g) => [`output0[${g}] = ${from.mean};`, `output1[${g}] = ${from.m2} / ${layout.size}.0;`];
    const { passes, scratch, constants } = momentsOnePass(layout, 1, { input0, finish, "outputs": 2 }, device.target.maxWorkgroups);
    const dispatches = passes.map((pass) => dispatcherOf(device, pipelineOf(device, pass.source), pass.workgroups));
    // The counters, then the partial moments (zeros, which the kernel writes), as the pass binds them.
    const own = [...constants, ...(scratch > 0 ? [{ "values": new Float32Array(scratch / 4), "dtype": "float32" }] : [])];
    return {
        "run": (inputs, outputs, kept) => {
            for (const dispatch of dispatches) {
                dispatch(inputs, [...kept.map((constant) => constant.data), ...outputs], kept.length);
            }
        },
        "source": passes.map((pass) => pass.source).join("\n"),
        "constants": own
    };
}
