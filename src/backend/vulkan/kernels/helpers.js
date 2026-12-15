// What turns the WGSL of a shader into kernels of the "vulkan" backend: compiled by the backend's
// compiler (../wgsl/) once a device per source, its pipeline the device's (device/pipelines.js);
// run as a dispatch whose push constants are the addresses of its buffers, in the order of their
// bindings: a kernel's inputs, then its result. Kernels only queue work; the device's submit()
// sends it.

import { compileWgsl } from "../wgsl/index.js";
import { supports } from "../dtypes.js";
import { elementwiseShader } from "./elementwise.js";

// Device -> source -> pipeline handle.
const pipelines = new WeakMap();

/** The pipeline of a shader's source on a device, compiled once. */
export function pipelineOf(device, source) {
    if (!pipelines.has(device)) {
        pipelines.set(device, new Map());
    }
    const known = pipelines.get(device);
    if (!known.has(source)) {
        const { words } = compileWgsl(source, device.target);
        known.set(source, device.pipeline(words));
    }
    return known.get(source);
}

// Queues a dispatch of a pipeline on buffers (ranges of the device's memory), their addresses its
// push constants.
function dispatch(device, pipeline, buffers, workgroups) {
    const addresses = new BigUint64Array(buffers.length);
    buffers.forEach((buffer, k) => {
        addresses[k] = buffer.address;
    });
    device.dispatch(pipeline, new Uint8Array(addresses.buffer), workgroups);
}

/**
 * A kernel of `op` that runs one compute shader: `shader(node, target)` returns { source,
 * workgroups, count }; the shader binds the node's inputs, then its result. A shader of no
 * invocations does not run.
 * - dtypes: the dtypes it handles (default: those whose result the GPU calculates exactly)
 * - cost:   its cost estimate for a node, for kernel selection
 */
export function shaderKernel(op, shader, { dtypes = (dtype) => supports(op, dtype), cost } = {}) {
    return {
        op,
        "backend": "vulkan",
        dtypes,
        ...(cost ? { cost } : {}),
        "create": (node, device) => {
            const { source, workgroups, count } = shader(node, device.target);
            const pipeline = count === 0 ? null : pipelineOf(device, source);
            return {
                "run": (inputs, output) => {
                    if (pipeline !== null) {
                        dispatch(device, pipeline, [...inputs.map((input) => input.data), output.data], workgroups);
                    }
                },
                "scratch": 0
            };
        }
    };
}

/**
 * The kernel generator's kernel of a fused group of element-wise instructions: an input that the
 * group reads from an output's buffer (group.aliases) is not bound on its own.
 */
export function emitElementwise(group, values, shapes, device) {
    const { source, workgroups, count } = elementwiseShader(group, values, shapes, device.target);
    const pipeline = count === 0 ? null : pipelineOf(device, source);
    const bound = group.inputs.flatMap((input, position) => (group.aliases?.has(input) ? [] : [position]));
    return {
        "run": (inputs, outputs) => {
            if (pipeline !== null) {
                dispatch(device, pipeline, [...bound.map((position) => inputs[position]), ...outputs], workgroups);
            }
        },
        source,
        "constants": []
    };
}
