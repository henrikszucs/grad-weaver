// The plan and the run of a step on a device whose memory is host memory ("js", "wasm"). Kernels
// run when they are called, so a run returns its results at once. They are the interpreter's
// results, value for value (see the note on NaN in compiler/program/index.js).
//
// The device allocates the plan's buffers and makes the typed arrays over them (arrayOf()). A
// device whose memory grows ("wasm") has a `generation`, raised whenever the arrays over its
// memory went stale; a run makes the plan's arrays again when it has changed.

import { computeDType, selectKernel } from "../../../backend/kernels.js";
import { getDType } from "../../dtype/index.js";
import { resolveShape, sizeOf } from "../../graph/shape.js";
import { Tensor } from "../../tensor.js";
import { feedValue, requireVariables } from "../step.js";
import { BufferPool, lastUses } from "./memory.js";
import { describe, generatedStep, hostStep, kernelNode } from "./steps.js";

/**
 * Prepares a step for one batch size (undefined for a step without a batch dimension).
 * - side:      { backend, device, generator }, which runs every unit (see sides.js)
 * - overrides: op -> kernel name, forced
 * - buffers:   collects the buffers that the plan allocates on the device
 * Returns { data, steps, external, buffers, arrays, generation, bytes, description }: a record
 * per value, the steps that run the units, the values that come from outside the step, the
 * plan's memory, the typed arrays over it, the device generation they were made in, the plan's
 * memory size, and a line per unit for plan().
 */
export function buildHostPlan(program, batch, { backend, device, generator }, overrides, buffers) {
    const { values, instructions, fetches, assigns } = program;

    // One record per value: { data, shape, dtype, constant, owned }. `data` of external
    // and passthrough values is set while the step runs; `owned` marks a buffer of the plan.
    const data = values.map((value) => {
        const constant = value.kind === "constant" ? value.data : null;
        return { "data": constant, "shape": null, "dtype": value.dtype, constant, "owned": false };
    });
    const shapeOf = (index) => {
        data[index].shape ??= resolveShape(values[index].shape, batch);
        return data[index].shape;
    };
    // The step's results: the values it fetches, and those it assigns to variables.
    const results = [...fetches, ...assigns.map((assign) => assign.value)];
    const used = new Set(results);
    instructions.forEach((unit) => unit.inputs.forEach((input) => used.add(input)));
    used.forEach(shapeOf);
    const external = [...used].filter((index) => values[index].kind === "input" || values[index].kind === "variable");

    // A value's buffer can be used again once the last unit that reads it has run. Free
    // buffers are kept by array type and length.
    let bytes = 0;
    // Each typed array of the plan, with its buffer and what it is made of: [{ array, buffer,
    // type, length }] (an array over a detached buffer has lost its length). The records of the
    // values that share a buffer share its array.
    const arrays = [];
    const pool = new BufferPool(data, lastUses(instructions, results).lastUse, {
        "keyOf": (index) => `${getDType(values[index].dtype).array.name}:${sizeOf(shapeOf(index))}`,
        "allocate": (index) => {
            const { array } = getDType(values[index].dtype);
            const length = sizeOf(shapeOf(index));
            const byteLength = length * array.BYTES_PER_ELEMENT;
            const buffer = device.allocate(byteLength);
            buffers.push(buffer);
            bytes += byteLength;
            const made = device.arrayOf(buffer, array, length);
            arrays.push({ "array": made, buffer, "type": array, length });
            return made;
        }
    });

    const steps = [];
    const description = [];
    instructions.forEach((unit, position) => {
        const layer = unit.scopes.join(", ");
        if (unit.passthrough) {
            // Same elements in the same order: the result is the input's memory.
            const [source] = unit.inputs;
            const target = unit.output;
            shapeOf(target);
            steps.push(() => {
                data[target].data = data[source].data;
            });
            description.push(describe(unit, layer, "(shares memory)", values[target].dtype));
        } else if (unit.fused) {
            unit.outputs.forEach((output) => pool.take(output));
            unit.members.forEach((member) => shapeOf(member.output));
            const kernel = generator.emit(unit, values, data.map((record) => record.shape));
            steps.push(generatedStep(kernel, unit.inputs.map((input) => data[input]), unit.outputs.map((output) => data[output])));
            const dtype = values[unit.members.at(-1).output].dtype;
            description.push(describe(unit, layer, `${generator.backend}.generated`, dtype, generator.computeDType?.(dtype) ?? dtype));
        } else {
            pool.take(unit.output);
            const node = kernelNode(unit, values, shapeOf);
            const kernel = selectKernel(node, backend, device, overrides);
            const { run } = kernel.create(node, device);
            steps.push(hostStep(run, unit.inputs.map((input) => data[input]), data[unit.output]));
            description.push(describe(unit, layer, kernel.name, node.output.dtype, computeDType(kernel, node.output.dtype)));
        }
        // Outputs are taken before inputs are given back, so a unit never writes into a
        // buffer it is still reading.
        pool.release(position);
    });

    // The arrays are made again at the first run: the plan's own allocations may have grown the
    // device's memory after some of them were made.
    return { data, steps, external, buffers, arrays, "generation": null, bytes, description };
}

// Makes the plan's typed arrays again if the device's memory has grown since they were made.
function refreshArrays(plan, device) {
    const { generation } = device;
    if (plan.generation === generation) {
        return;
    }
    const fresh = new Map(plan.arrays.map(({ array, buffer, type, length }) => [array, device.arrayOf(buffer, type, length)]));
    for (const record of plan.data) {
        if (record.owned) {
            record.data = fresh.get(record.data);
        }
    }
    plan.arrays = plan.arrays.map((entry) => ({ ...entry, "array": fresh.get(entry.array) }));
    plan.generation = generation;
}

// The data of the values that come from outside the step (inputs and variables), by value, as
// functions that give it. Checked before anything is prepared, so that a missing or misshapen
// input is reported as such. A variable's data is taken when the step runs: on a device whose
// memory grows, preparing the plan can make the arrays it had stale.
export function outsideValues(program, feeds, variables) {
    const outside = new Map();
    program.values.forEach((value, index) => {
        if (value.kind === "input") {
            const { data } = feedValue({ "attrs": value }, feeds[value.name]);
            outside.set(index, () => data);
        } else if (value.kind === "variable") {
            requireVariables(variables, value.name);
            outside.set(index, () => variables.get(value.name).data);
        }
    });
    if (program.assigns.length > 0) {
        requireVariables(variables, program.assigns[0].variable);
    }
    return outside;
}

// Runs a prepared plan on `device` with the data from outside the step (see outsideValues()).
// Returns one new Tensor per fetch, and gives the assigned variables their new values.
export function runHostPlan(plan, program, outside, variables, device) {
    // A variable store that allocates a variable's memory when it is first read may grow the
    // device's memory, which makes the arrays taken before stale: then they are taken again.
    let generation;
    do {
        generation = device.generation;
        for (const index of plan.external) {
            plan.data[index].data = outside.get(index)();
        }
    } while (generation !== device.generation);
    refreshArrays(plan, device);
    let results;
    let updates;
    try {
        for (const step of plan.steps) {
            step();
        }
        // Results are copied out: the buffers they are in are used again by the next run.
        results = program.fetches.map((index) => {
            const { data, shape, dtype } = plan.data[index];
            return new Tensor(data.slice(), [...shape], { dtype });
        });
        // Every new value is taken before any variable changes: an assigned value may be
        // another variable's current data.
        updates = program.assigns.map(({ variable, value }) => [variable, plan.data[value].data.slice()]);
    } finally {
        // The plan does not hold on to what was fed.
        for (const record of plan.data) {
            if (!record.owned) {
                record.data = record.constant;
            }
        }
    }
    for (const [variable, data] of updates) {
        variables.set(variable, data);
    }
    return results;
}
