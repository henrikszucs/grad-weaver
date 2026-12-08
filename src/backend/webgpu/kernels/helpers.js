// What turns shaders into kernels of the "webgpu" backend: a kernel that runs several shaders in
// turn, one that runs one, and the generator's kernel of a fused element-wise group. Kernels
// only queue work: their run() records a dispatch into the device's command encoder, and the
// device's submit() sends it.

import { supports } from "../dtypes/index.js";
import { elementwiseShader } from "../wgsl/index.js";

/**
 * The bind group of a pipeline for a list of buffers, made again only when a buffer changes (a
 * variable's buffer differs from one pass of a dataset to the next). Returns
 * bind(buffers) -> the bind group.
 */
export function bindingOf(device, pipeline) {
    let bound = [];
    let group = null;
    return (buffers) => {
        if (group === null || buffers.some((buffer, index) => buffer !== bound[index])) {
            group = device.bindGroup(pipeline, buffers);
            bound = buffers;
        }
        return group;
    };
}

/**
 * A kernel of `op` that runs one compute shader or several in turn. `build(node, target)` returns
 * { passes: [{ source, workgroups, count }], scratch, constants }: the shaders, the bytes of
 * scratch memory the kernel needs, which the plan allocates, and the kernel's constants
 * ([{ values, dtype }], none by default: a table, which the plan writes to the GPU once). A pass
 * binds the node's inputs (those whose indices are in its `inputs`, if it has them), the
 * constants, the scratch memory if there is any, then the result (unless its `result` is false).
 * A pass of no invocations (`count` 0) does not run.
 * - dtypes: the dtypes it handles (default: every dtype whose result the GPU calculates exactly,
 *           supports() in dtypes/index.js)
 * - cost:   its cost estimate for a node, for kernel selection
 */
export function passesKernel(op, build, { dtypes = (dtype) => supports(op, dtype), cost } = {}) {
    return {
        op,
        "backend": "webgpu",
        dtypes,
        ...(cost ? { cost } : {}),
        "create": (node, device) => {
            const { passes, scratch, constants = [] } = build(node, device.target);
            const every = node.inputs.map((_, index) => index);
            const prepared = passes.filter((pass) => pass.count > 0).map((pass) => {
                const pipeline = device.pipeline(pass.source);
                return { pipeline, "bind": bindingOf(device, pipeline), "inputs": pass.inputs ?? every, "result": pass.result ?? true, "workgroups": pass.workgroups };
            });
            return {
                "run": (inputs, output, own, kept = []) => {
                    for (const pass of prepared) {
                        const buffers = [...pass.inputs.map((index) => inputs[index].data), ...kept.map((constant) => constant.data), ...(scratch > 0 ? [own] : []), ...(pass.result ? [output.data] : [])];
                        device.dispatch(pass.pipeline, pass.bind(buffers), pass.workgroups);
                    }
                },
                scratch,
                constants
            };
        }
    };
}

/**
 * A kernel of `op` that runs one compute shader, which binds the node's inputs, its constants, then
 * its result: `shader(node, target)` returns { source, workgroups, count, constants }, constants
 * as passesKernel()'s (none if left out). Options as passesKernel()'s.
 */
export function shaderKernel(op, shader, options) {
    return passesKernel(op, (node, target) => {
        const { constants = [], ...pass } = shader(node, target);
        return { "passes": [pass], "scratch": 0, constants };
    }, options);
}

// The kernel generator: one shader for each fused group of element-wise instructions. An input
// that the group reads from an output's buffer (group.aliases) is not bound on its own.
export function emitElementwise(group, values, shapes, device) {
    const { source, workgroups, count } = elementwiseShader(group, values, shapes, device.target);
    const pipeline = device.pipeline(source);
    const bind = bindingOf(device, pipeline);
    const bound = group.inputs.flatMap((input, position) => (group.aliases?.has(input) ? [] : [position]));
    return {
        "run": (inputs, outputs) => {
            if (count === 0) {
                return;
            }
            device.dispatch(pipeline, bind([...bound.map((position) => inputs[position]), ...outputs]), workgroups);
        },
        source
    };
}
