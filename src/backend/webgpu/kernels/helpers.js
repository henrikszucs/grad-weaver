// What turns shaders into kernels of the "webgpu" backend: a kernel that runs one shader, one
// that runs several in turn, and the generator's kernel of a fused element-wise group. Kernels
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
 * A kernel of `op` that runs one compute shader. `shader(node, target)` returns { source,
 * workgroups, count }. It handles every dtype whose result the GPU calculates exactly (see
 * supports() in dtypes/index.js).
 */
export function shaderKernel(op, shader) {
    return {
        op,
        "backend": "webgpu",
        "dtypes": (dtype) => supports(op, dtype),
        "create": (node, device) => {
            const { source, workgroups, count } = shader(node, device.target);
            const pipeline = device.pipeline(source);
            const bind = bindingOf(device, pipeline);
            return {
                "run": (inputs, output) => {
                    if (count === 0) {
                        return;
                    }
                    device.dispatch(pipeline, bind([...inputs.map((input) => input.data), output.data]), workgroups);
                },
                source
            };
        }
    };
}

/**
 * A kernel of `op` that runs several shaders in turn. `build(node, target)` returns
 * { passes: [{ source, workgroups, count }], scratch }: every pass binds the node's inputs, the
 * kernel's scratch memory (`scratch` bytes, which the plan allocates), then the result.
 * - dtypes: the dtypes it handles (default: float32 only)
 * - cost:   its cost estimate for a node, for kernel selection
 */
export function passesKernel(op, build, { dtypes = ["float32"], cost } = {}) {
    return {
        op,
        "backend": "webgpu",
        dtypes,
        ...(cost ? { cost } : {}),
        "create": (node, device) => {
            const { passes, scratch } = build(node, device.target);
            const prepared = passes.map((pass) => {
                const pipeline = device.pipeline(pass.source);
                return { ...pass, pipeline, "bind": bindingOf(device, pipeline) };
            });
            return {
                "run": (inputs, output, own) => {
                    const buffers = [...inputs.map((input) => input.data), own, output.data];
                    for (const pass of prepared) {
                        if (pass.count === 0) {
                            continue;
                        }
                        device.dispatch(pass.pipeline, pass.bind(buffers), pass.workgroups);
                    }
                },
                "source": prepared.map((pass) => pass.source).join("\n\n"),
                scratch
            };
        }
    };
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
