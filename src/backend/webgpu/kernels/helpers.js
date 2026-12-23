// What turns shaders into kernels of the "webgpu" backend: a kernel that runs several shaders in
// turn, one that runs one, and the generator's kernel of a fused element-wise group. Kernels
// only queue work: their run() records a dispatch into the device's command encoder, and the
// device's submit() sends it. Where a shader's source can serve every batch size, it reads the
// numbers of its plan's from parameters, a constant of the kernel's (batch-sizes.js).

import { resolveShape } from "../../../core/graph/shape.js";
import { supports } from "../dtypes.js";
import { elementwiseShader } from "../wgsl/index.js";
import { batchOf, batchOfNode, generalPasses, nodeAt } from "./batch-sizes.js";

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
 *           supports() in dtypes.js)
 * - cost:   its cost estimate for a node, for kernel selection
 */
export function passesKernel(op, build, { dtypes = (dtype) => supports(op, dtype), cost } = {}) {
    return {
        op,
        "backend": "webgpu",
        dtypes,
        ...(cost ? { cost } : {}),
        "create": (node, device) => {
            let built = null;
            const passes = generalPasses(device, node.anyBatch ? batchOfNode(node) : undefined, (batch) => {
                const made = build(batch === undefined ? node : nodeAt(node, batch), device.target);
                built ??= made;
                return made;
            });
            const { scratch, constants = [] } = built;
            const every = node.inputs.map((_, index) => index);
            // The parameters of every pass, one after another, in a constant after the kernel's.
            const parameters = [];
            const prepared = passes.filter((pass) => pass.count > 0).map((pass) => {
                const inputs = pass.inputs ?? every;
                const result = pass.result ?? true;
                const bound = inputs.length + constants.length + (scratch > 0 ? 1 : 0) + (result ? 1 : 0);
                const general = pass.general !== null && bound < device.maxBindings ? pass.general : null;
                const pipeline = device.pipeline(general === null ? pass.source : general.text(bound, parameters.length));
                const at = parameters.length;
                if (general !== null) {
                    parameters.push(...general.values);
                }
                return { pipeline, "bind": bindingOf(device, pipeline), inputs, result, "workgroups": pass.workgroups, "parameters": general === null ? null : at };
            });
            return {
                "run": (inputs, output, own, kept = []) => {
                    const values = kept.slice(0, constants.length).map((constant) => constant.data);
                    for (const pass of prepared) {
                        const buffers = [...pass.inputs.map((index) => inputs[index].data), ...values, ...(scratch > 0 ? [own] : []), ...(pass.result ? [output.data] : [])];
                        if (pass.parameters !== null) {
                            buffers.push(kept[constants.length].data);
                        }
                        device.dispatch(pass.pipeline, pass.bind(buffers), pass.workgroups);
                    }
                },
                scratch,
                "constants": parameters.length === 0 ? constants : [...constants, { "values": Uint32Array.from(parameters), "dtype": "uint32" }]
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
// that the group reads from an output's buffer (group.aliases) is not bound on its own. Its
// parameters, where its source serves every batch size, are its constant.
export function emitElementwise(group, values, shapes, device) {
    // The values of the group, and those it reads through views (core/compiler/views.js).
    const viewed = [...(group.views ?? new Map()).values()].flatMap((view) => view.chain.map((instruction) => instruction.output));
    const indices = [...group.inputs, ...group.outputs, ...group.members.map((member) => member.output), ...viewed];
    const shapesAt = (batch) => {
        const at = [];
        indices.forEach((index) => {
            at[index] = resolveShape(values[index].shape, batch);
        });
        return at;
    };
    const [pass] = generalPasses(device, group.anyBatch ? batchOf(indices.map((index) => [values[index].shape, shapes[index]])) : undefined, (batch) => {
        const { source, workgroups, count } = elementwiseShader(group, values, batch === undefined ? shapes : shapesAt(batch), device.target);
        return { "passes": [{ source, workgroups, count }] };
    });
    const bound = group.inputs.flatMap((input, position) => (group.aliases?.has(input) ? [] : [position]));
    const binding = bound.length + group.outputs.length;
    const general = pass.general !== null && binding < device.maxBindings ? pass.general : null;
    const source = general === null ? pass.source : general.text(binding, 0);
    const pipeline = device.pipeline(source);
    const bind = bindingOf(device, pipeline);
    return {
        "run": (inputs, outputs, kept) => {
            if (pass.count === 0) {
                return;
            }
            const buffers = [...bound.map((position) => inputs[position]), ...outputs];
            if (general !== null) {
                buffers.push(kept[0].data);
            }
            device.dispatch(pipeline, bind(buffers), pass.workgroups);
        },
        source,
        "constants": general === null ? [] : [{ "values": general.values, "dtype": "uint32" }]
    };
}
