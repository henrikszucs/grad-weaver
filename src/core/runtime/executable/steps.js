// What the plans on both kinds of devices (host-plan.js, device-plan.js) share: the values a unit
// computes, the node its kernel is chosen for, the steps of host kernels and of generated
// kernels, a unit's line in plan(), and the checks of the variable store a run is given.

import { getDType } from "../../dtype/index.js";
import { requireVariables } from "../step.js";

// The values a unit computes: a fused group's outputs, or an instruction's output.
export function outputsOf(unit) {
    return unit.fused ? unit.outputs : [unit.output];
}

// The node that a unit's kernel is chosen and created for: its op, with concrete shapes.
export function kernelNode(unit, values, shapeOf) {
    return {
        "op": unit.op,
        "attrs": unit.attrs,
        "inputs": unit.inputs.map((input) => ({ "shape": shapeOf(input), "dtype": values[input].dtype })),
        "output": { "shape": shapeOf(unit.output), "dtype": values[unit.output].dtype }
    };
}

// A unit's line in plan().
export function describe(unit, layer, kernel, dtype, computeDType = dtype) {
    const op = unit.fused ? `fused(${unit.members.map((member) => member.op).join(", ")})` : unit.op;
    return { op, layer, kernel, dtype, computeDType, "layout": "canonical" };
}

// The step of a kernel that runs on the host: it calculates with ordinary numbers, and a result
// of a narrow dtype is rounded afterwards. `scratch` is the record of its scratch memory, or null.
// Returns nothing, or a Promise where the kernel returns one (a CPU device whose threads are
// waited for asynchronously), which resolves once the result is in place.
export function hostStep(run, inputs, output, scratch = null) {
    const { packed } = getDType(output.dtype);
    const finish = (result) => {
        if (result !== output.data) {
            output.data.set(result);
        }
        if (packed) {
            output.data.set(packed.quantize(output.data));
        }
    };
    return () => {
        const result = run(inputs, output, scratch?.data);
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
export function generatedStep(kernel, inputs, outputs) {
    const arrays = new Array(inputs.length);
    const results = new Array(outputs.length);
    return () => {
        for (let i = 0; i < inputs.length; i++) {
            arrays[i] = inputs[i].data;
        }
        for (let i = 0; i < outputs.length; i++) {
            results[i] = outputs[i].data;
        }
        return kernel.run(arrays, results);
    };
}

export function requireDeviceVariables(variables, name) {
    requireVariables(variables, name);
    if (typeof variables.deviceData !== "function") {
        throw new TypeError("A step on a device with memory of its own needs a DeviceVariableStore for its variables.");
    }
}
