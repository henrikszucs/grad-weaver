// What the plans on both kinds of devices (host-plan.js, device-plan.js) share: the records of
// values, the key of host arrays in a pool, the values a unit computes, a finished product's units
// at a batch size, a unit's kernel and the
// rounding of one cast around on a device, the steps of passthrough units, host kernels and
// generated kernels, a unit's line in plan(), and the checks of the variable store a run is given.

import { kernelNode, kernelTakes, selectKernel } from "../../../backend/kernels.js";
import { getDType } from "../../dtype/index.js";
import { sizeOf } from "../../graph/shape.js";
import { requireVariables } from "../step.js";
import { sumsInFloat32 } from "../../../ops/definitions/linalg.js";

// One record per value of a program: { data, shape, dtype, constant, owned }. A constant's
// `data` is its values; other values get theirs from the plan or while the step runs; `owned`
// marks memory of the plan.
export function valueRecords(values) {
    return values.map((value) => {
        const constant = value.kind === "constant" ? value.data : null;
        return { "data": constant, "shape": null, "dtype": value.dtype, constant, "owned": false };
    });
}

// The key under which a plan's pool keeps a host array: its type and its length.
export function hostArrayKey(dtype, length) {
    return `${getDType(dtype).array.name}:${length}`;
}

// The values a unit computes: a fused group's outputs, or an instruction's output.
export function outputsOf(unit) {
    return unit.fused ? unit.outputs : [unit.output];
}

/**
 * The units a device plan runs for a unit of a step, at its batch size: a product finished by the
 * work of a group (compiler/epilogues.js), a reduction of the work of one (compiler/prologues.js),
 * or a value's mean and variance (compiler/statistics.js), as one unit where the side's generator
 * takes it at these shapes (its finishes(), starts() or joinsStatistics()), else the two apart, in
 * order; any other unit as it is. `shapeOf`
 * resolves a value's shape into `shapes`, which the generator reads.
 */
export function unitsAt(unit, { generator, device }, values, shapeOf, shapes) {
    if (unit.product) {
        [...unit.product.inputs, unit.product.output].forEach(shapeOf);
        return generator.finishes(unit, values, shapes, device) ? [unit] : [unit.product, unit.group];
    }
    if (unit.reduction) {
        [...unit.reduction.inputs, unit.reduction.output].forEach(shapeOf);
        unit.members.forEach((member) => shapeOf(member.output));
        return generator.starts(unit, values, shapes, device) ? [unit] : [unit.group, unit.reduction];
    }
    if (unit.statistics) {
        const { mean, variance } = unit.statistics;
        [...mean.inputs, mean.output, variance.output].forEach(shapeOf);
        return generator.joinsStatistics(unit, values, shapes, device) ? [unit] : [mean, variance];
    }
    // A group that reads through views (core/compiler/views.js) reads the values along them too.
    unit.views?.forEach((view) => view.chain.forEach((instruction) => shapeOf(instruction.output)));
    return [unit];
}

// The node that a unit's kernel is chosen and created for: its op, with concrete shapes, and the
// symbolic shape of each value (with BATCH), from which a kernel can tell what follows the batch
// size; and `anyBatch` where it is made for a plan of any batch size, for which a kernel serves
// any where it can (backend/webgpu/kernels/batch-sizes.js).
function unitNode(unit, values, shapeOf, anyBatch = false, packed = null) {
    const record = (index) => ({ "shape": shapeOf(index), "dtype": values[index].dtype, "symbolic": values[index].shape });
    return { "op": unit.op, "attrs": unit.attrs, "inputs": unit.inputs.map(record), "output": record(unit.output), ...(anyBatch ? { anyBatch } : {}), ...(packed?.size > 0 ? { packed } : {}) };
}

/** The kernel chosen for a unit (neither fused nor a passthrough), as unitKernel() chooses it. */
export function kernelOfUnit(unit, values, shapeOf, { backend, device, overrides }) {
    return selectKernel(unitNode(unit, values, shapeOf), backend, device, overrides);
}

// The kernel of a unit that is neither fused nor a passthrough, on `backend` and `device`: chosen
// for its node, and made: { run, scratch (bytes), scratchLayout (what a device of typed memory
// makes its scratch memory as, or undefined), constants ([{ values, dtype }], arrays the kernel
// reads, which a plan puts on the device once: a table of weights, say), as (the dtype the kernel
// is made for: the result's, or the one it is cast around in), line (its line in plan()) }.
export function unitKernel(unit, values, shapeOf, { backend, device, overrides, layer, anyBatch, packed = null }) {
    const node = unitNode(unit, values, shapeOf, anyBatch, packed);
    const kernel = selectKernel(node, backend, device, overrides);
    // Made for the node as the kernel sees it: cast around, the step rounds its result.
    const { run, scratch = 0, scratchLayout, constants = [] } = kernel.create(kernelNode(kernel, node, device), device);
    const { compute, accumulate, as } = kernelTakes(kernel, node.output.dtype, device);
    // A product that sums in float32 (its `accumulate`) says so, whatever its kernel's entry.
    const sums = node.attrs?.accumulate !== undefined && sumsInFloat32(node.attrs, node.stored ?? node.output.dtype) ? "float32" : accumulate;
    return { run, scratch, scratchLayout, constants, as, "line": describe(unit, layer, kernel.name, node.output.dtype, compute, sums) };
}

/**
 * A kernel cast around on a device with memory of its own (kernelTakes() in
 * backend/kernel-dtypes.js): it writes its result `as` (float32) into memory of its own, which
 * `allocate(byteLength)` gives, and the backend's kernel of `cast` rounds that into `output`, the
 * unit's record. Returns { record, round() }: the record the kernel writes, and the rounding.
 */
export function castAround(output, as, { backend, device, allocate }) {
    const { shape, dtype } = output;
    const node = { "op": "cast", "attrs": { dtype }, "inputs": [{ shape, "dtype": as }], "output": { shape, dtype } };
    const { run } = selectKernel(node, backend, device).create(node, device);
    const record = { "data": allocate(device.byteLength(as, sizeOf(shape))), shape, "dtype": as };
    return { record, "round": () => run([record], output, null, []) };
}

// A kernel's constants as records on the host, which a run hands to the kernel: their values.
export function hostConstants(constants) {
    return constants.map(({ values, dtype }) => ({ "data": values, "shape": [values.length], dtype }));
}

// The step of a unit that passes its input through: its result is the input's memory.
export function passthroughStep(unit, records) {
    const [source] = unit.inputs;
    return () => {
        records[unit.output].data = records[source].data;
    };
}

// A unit's line in plan().
export function describe(unit, layer, kernel, dtype, computeDType = dtype, accumulateDType = computeDType) {
    const op = unit.fused ? `fused(${[unit.product, ...unit.members, unit.reduction].filter(Boolean).map((member) => member.op).join(", ")})` : unit.op;
    return { op, layer, kernel, dtype, computeDType, accumulateDType, "layout": "canonical" };
}

// The step of a kernel that runs on the host: it calculates with ordinary numbers, and a result
// of a narrow dtype is rounded afterwards. `scratch` is the record of its scratch memory, or null,
// and `constants` the records of its constants (hostConstants()).
// Returns nothing, or a Promise where the kernel returns one (a CPU device whose threads are
// waited for asynchronously), which resolves once the result is in place.
export function hostStep(run, inputs, output, scratch = null, constants = []) {
    const { packed } = getDType(output.dtype);
    const finish = (result) => {
        // A kernel that returns nothing wrote output.data (KernelInstance.run: TypedArray | void).
        if (result !== undefined && result !== output.data) {
            output.data.set(result);
        }
        if (packed) {
            output.data.set(packed.quantize(output.data));
        }
    };
    return () => {
        const result = run(inputs, output, scratch?.data, constants);
        if (result instanceof Promise) {
            return result.then(finish);
        }
        finish(result);
        return undefined;
    };
}

// The step of a generated kernel, which computes a fused group. It takes the data of its inputs'
// and outputs' records when it runs: values from outside the step, passthrough results and
// values assigned in place (in-place.js) have theirs only while the step runs. Returns what the
// kernel returns: nothing, or a Promise (see hostStep()).
export function generatedStep(kernel, inputs, outputs, kept = []) {
    const arrays = new Array(inputs.length);
    const results = new Array(outputs.length);
    return () => {
        for (let i = 0; i < inputs.length; i++) {
            arrays[i] = inputs[i].data;
        }
        for (let i = 0; i < outputs.length; i++) {
            results[i] = outputs[i].data;
        }
        return kernel.run(arrays, results, kept);
    };
}

export function requireDeviceVariables(variables, name) {
    requireVariables(variables, name);
    if (typeof variables.deviceData !== "function") {
        throw new TypeError("A step on a device with memory of its own needs a DeviceVariableStore for its variables.");
    }
}
