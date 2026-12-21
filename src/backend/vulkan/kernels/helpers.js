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

/**
 * The pipeline of a shader's source on a device, compiled once; `occupancy`, where a pass asks for
 * it, the workgroups a multiprocessor should fit, which "cuda" tells ptxas and "vulkan" has no say
 * over (a source always asks for the same).
 */
export function pipelineOf(device, source, occupancy = null) {
    if (!pipelines.has(device)) {
        pipelines.set(device, new Map());
    }
    const known = pipelines.get(device);
    if (!known.has(source)) {
        const { words } = compileWgsl(source, device.target);
        known.set(source, device.pipeline(words, occupancy));
    }
    return known.get(source);
}

/**
 * The dispatches of one pass of a kernel: dispatch(reads, writes, both) queues a run of the
 * pipeline on buffers (ranges of the device's memory), their addresses its push constants: those
 * it reads, then those it writes, of which the first `both` are read too (scratch memory). The
 * push constants (in an ArrayBuffer of their own) and what it touches (the buffers' ranges) are
 * made again only when a buffer changes, which a plan's runs seldom do.
 */
export function dispatcherOf(device, pipeline, workgroups) {
    let bound = [];
    let constants = null;
    let access = null;
    return (reads, writes, both = 0) => {
        const count = reads.length + writes.length;
        const same = bound.length === count && reads.every((buffer, k) => buffer === bound[k]) && writes.every((buffer, k) => buffer === bound[reads.length + k]);
        if (!same) {
            bound = [...reads, ...writes];
            const addresses = new BigUint64Array(new ArrayBuffer(8 * count));
            bound.forEach((buffer, k) => {
                addresses[k] = buffer.address;
            });
            constants = new Uint8Array(addresses.buffer);
            access = { "reads": [...reads, ...writes.slice(0, both)].map((buffer) => buffer.range), "writes": writes.map((buffer) => buffer.range) };
        }
        device.dispatch(pipeline, constants, workgroups, access);
    };
}

/**
 * A kernel of `op` that runs one compute shader or several in turn, as WebGPU's passesKernel()
 * (../../webgpu/kernels/helpers.js), whose shaders it compiles: `build(node, target)` returns
 * { passes: [{ source, workgroups, count, inputs, result, occupancy }], scratch, constants }. A pass binds
 * the node's inputs (those of its `inputs`, if it has them), the constants, those it writes last
 * (`written`: a split sum's counters, ../../webgpu/shaders/last-workgroup.js), the scratch memory
 * if there is any, then the result (unless its `result` is false); a pass of no invocations does
 * not run. Each source is compiled for its batch size (WebGPU's general sources, whose sizes are
 * read from parameters, are not used yet).
 * - dtypes:  the dtypes it handles (default: those whose result the GPU calculates exactly)
 * - cost:    its cost estimate for a node, for kernel selection
 * - backend: the backend it is for: "vulkan" (default), or "cuda", whose devices take SPIR-V too
 */
export function passesKernel(op, build, { dtypes = (dtype) => supports(op, dtype), cost, backend = "vulkan" } = {}) {
    return {
        op,
        backend,
        dtypes,
        ...(cost ? { cost } : {}),
        "create": (node, device) => {
            const { passes, scratch, constants = [] } = build(node, device.target);
            const every = node.inputs.map((_, index) => index);
            const prepared = passes.filter((pass) => pass.count > 0).map((pass) => ({
                "dispatch": dispatcherOf(device, pipelineOf(device, pass.source, pass.occupancy ?? null), pass.workgroups),
                "inputs": pass.inputs ?? every,
                "result": pass.result ?? true
            }));
            return {
                "run": (inputs, output, own, kept = []) => {
                    const values = kept.slice(0, constants.length).map((constant) => constant.data);
                    const read = values.filter((_, k) => !constants[k].written);
                    const both = [...values.filter((_, k) => constants[k].written), ...(scratch > 0 ? [own] : [])];
                    for (const pass of prepared) {
                        pass.dispatch([...pass.inputs.map((index) => inputs[index].data), ...read], [...both, ...(pass.result ? [output.data] : [])], both.length);
                    }
                },
                scratch,
                constants
            };
        }
    };
}

/**
 * A kernel of `op` that runs one compute shader, which binds the node's inputs, its constants,
 * then its result: `shader(node, target)` returns { source, workgroups, count, constants }.
 * Options as passesKernel()'s.
 */
export function shaderKernel(op, shader, options) {
    return passesKernel(op, (node, target) => {
        const { constants = [], ...pass } = shader(node, target);
        return { "passes": [pass], "scratch": 0, constants };
    }, options);
}

/**
 * The kernel generator's kernel of a fused group of element-wise instructions: an input that the
 * group reads from an output's buffer (group.aliases) is not bound on its own.
 */
export function emitElementwise(group, values, shapes, device) {
    const { source, workgroups, count } = elementwiseShader(group, values, shapes, device.target);
    const dispatch = count === 0 ? null : dispatcherOf(device, pipelineOf(device, source), workgroups);
    const bound = group.inputs.flatMap((input, position) => (group.aliases?.has(input) ? [] : [position]));
    return {
        "run": (inputs, outputs) => {
            if (dispatch !== null) {
                dispatch(bound.map((position) => inputs[position]), outputs);
            }
        },
        source,
        "constants": []
    };
}
