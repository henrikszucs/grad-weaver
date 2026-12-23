// The "webgpu" generator's kernel of a value's statistics (core/compiler/statistics.js): the mean
// and the variance of x over the same axes, a batch normalization's, read from x once where two
// kernels read it. WebGPU has no fence of the device's scope, so its passes are those of
// ../shaders/statistics.js: the moments, their chunks merged, then the mean and the variance. Its
// scratch memory is a constant of its own (zeros, which the kernel writes), since generated
// kernels have none; its source serves every batch size where it can (batch-sizes.js).

import { resolveShape } from "../../../core/graph/shape.js";
import { STATISTICS_DTYPES, statisticsPasses } from "../shaders/statistics.js";
import { batchOf, generalPasses } from "./batch-sizes.js";
import { bindingOf } from "./helpers.js";

export { joinsStatistics } from "../shaders/statistics.js";

/**
 * The generator's canJoinStatistics(mean, variance, program, device): whether `device` works out
 * a mean and a variance of one value in one kernel: results of float32, of a value of float32 or
 * bfloat16 (reduceWidened's), on a device that binds the value, the scratch memory and both
 * results.
 */
export function canJoinStatistics(mean, variance, { values }, device) {
    return STATISTICS_DTYPES.has(values[mean.inputs[0]].dtype) && values[mean.output].dtype === "float32"
        && values[variance.output].dtype === "float32" && device.maxBindings >= 4;
}

/**
 * The generator's kernel of a unit's statistics, at shapes that joinsStatistics() takes. Each pass
 * binds x, the scratch memory, the results it writes, then, where its source serves every batch
 * size, its parameters: those of every pass, one after another, in a constant after the scratch.
 */
export function emitStatistics(unit, values, shapes, device) {
    const indices = [unit.statistics.mean.inputs[0], ...unit.outputs];
    const shapesAt = (batch) => {
        const at = [];
        indices.forEach((index) => {
            at[index] = resolveShape(values[index].shape, batch);
        });
        return at;
    };
    let built = null;
    const passes = generalPasses(device, unit.anyBatch ? batchOf(indices.map((index) => [values[index].shape, shapes[index]])) : undefined, (batch) => {
        const made = statisticsPasses(unit, values, batch === undefined ? shapes : shapesAt(batch), device.target);
        built ??= made;
        return made;
    });
    const parameters = [];
    const prepared = passes.filter((pass) => pass.count > 0).map((pass) => {
        const { outputs } = pass;
        const bound = 2 + outputs;
        const general = pass.general !== null && bound < device.maxBindings ? pass.general : null;
        const pipeline = device.pipeline(general === null ? pass.source : general.text(bound, parameters.length));
        const at = parameters.length;
        if (general !== null) {
            parameters.push(...general.values);
        }
        return { pipeline, "bind": bindingOf(device, pipeline), outputs, "workgroups": pass.workgroups, "parameters": general === null ? null : at };
    });
    return {
        "run": (inputs, outputs, kept) => {
            for (const pass of prepared) {
                const buffers = [inputs[0], kept[0].data, ...outputs.slice(0, pass.outputs)];
                if (pass.parameters !== null) {
                    buffers.push(kept[1].data);
                }
                device.dispatch(pass.pipeline, pass.bind(buffers), pass.workgroups);
            }
        },
        "source": passes.map((pass) => pass.source).join("\n"),
        "constants": [{ "values": new Float32Array(built.scratch / 4), "dtype": "float32" }, ...(parameters.length === 0 ? [] : [{ "values": Uint32Array.from(parameters), "dtype": "uint32" }])]
    };
}
