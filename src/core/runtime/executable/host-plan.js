// The plan and the run of a step on a device whose memory is host memory ("js", "wasm"). Kernels
// run when they are called, so a run returns its results at once; on a device whose threads are
// waited for asynchronously (backend/js/threads/pool.js), a kernel that shares its work with them
// returns a Promise, and so does the run. They are the interpreter's results, value for value (see
// the note on NaN in compiler/program/index.js).
//
// The device allocates the plan's buffers and makes the typed arrays over them (arrayOf()). A
// device whose memory grows ("wasm") has a `generation`, raised whenever the arrays over its
// memory went stale; a run makes the plan's arrays again when it has changed. Where the device's
// kernels need their operands in its memory, constants, inputs and variables are copied in
// (host-memory.js).

import { computeDType, selectKernel } from "../../../backend/kernels.js";
import { getDType } from "../../dtype/index.js";
import { resolveShape, sizeOf } from "../../graph/shape.js";
import { Tensor } from "../../tensor.js";
import { feedValue, requireVariables } from "../step.js";
import { needsOperandsInMemory, stageOperands, takeExternal } from "./host-memory.js";
import { BufferPool, lastUses } from "./memory.js";
import { describe, generatedStep, hostStep, kernelNode } from "./steps.js";

/**
 * Prepares a step for one batch size (undefined for a step without a batch dimension).
 * - side:      { backend, device, generator }, which runs every unit (see sides.js)
 * - overrides: op -> kernel name, forced
 * - buffers:   collects the buffers that the plan allocates on the device
 * A kernel may ask for scratch memory: create() returns `scratch` (bytes) next to run(), which the
 * plan allocates and run(inputs, output, scratch) is given, as a Uint8Array.
 * Returns { data, scratch, steps, external, buffers, arrays, generation, staging, bytes,
 * description }: a record per value, and one per kernel's scratch memory, the steps that run the
 * units, the values that come from outside the step, the plan's memory, the typed arrays over it,
 * the device generation they were made in, the regions that values from outside are copied into
 * (null where nothing is), the plan's memory size, and a line per unit for plan().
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
    const newArray = (type, length) => {
        const buffer = device.allocate(length * type.BYTES_PER_ELEMENT);
        buffers.push(buffer);
        bytes += length * type.BYTES_PER_ELEMENT;
        const entry = { "array": device.arrayOf(buffer, type, length), buffer, type, length };
        arrays.push(entry);
        return entry;
    };
    const staging = needsOperandsInMemory(device) ? stageOperands(values, data, used, external, newArray) : null;
    const pool = new BufferPool(data, lastUses(instructions, results).lastUse, {
        "keyOf": (index) => `${getDType(values[index].dtype).array.name}:${sizeOf(shapeOf(index))}`,
        "allocate": (index) => newArray(getDType(values[index].dtype).array, sizeOf(shapeOf(index))).array
    });

    const steps = [];
    const description = [];
    // Records of the kernels' scratch memory: { data, owned }.
    const scratch = [];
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
            const kernel = generator.emit(unit, values, data.map((record) => record.shape), device);
            steps.push(generatedStep(kernel, unit.inputs.map((input) => data[input]), unit.outputs.map((output) => data[output])));
            const dtype = values[unit.members.at(-1).output].dtype;
            description.push(describe(unit, layer, `${generator.backend}.generated`, dtype, generator.computeDType?.(dtype) ?? dtype));
        } else {
            pool.take(unit.output);
            const node = kernelNode(unit, values, shapeOf);
            const kernel = selectKernel(node, backend, device, overrides);
            const { run, scratch: size = 0 } = kernel.create(node, device);
            const own = size > 0 ? { "data": newArray(Uint8Array, size).array, "owned": true } : null;
            if (own !== null) {
                scratch.push(own);
            }
            steps.push(hostStep(run, unit.inputs.map((input) => data[input]), data[unit.output], own));
            description.push(describe(unit, layer, kernel.name, node.output.dtype, computeDType(kernel, node.output.dtype)));
        }
        // Outputs are taken before inputs are given back, so a unit never writes into a
        // buffer it is still reading.
        pool.release(position);
    });

    // The arrays are made again at the first run: the plan's own allocations may have grown the
    // device's memory after some of them were made.
    return { data, scratch, steps, external, buffers, arrays, "generation": null, staging, bytes, description };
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
// Returns one new Tensor per fetch, and gives the assigned variables their new values. Where a
// step returns a Promise (a CPU device whose threads are waited for asynchronously), the steps
// after it wait for it, and the run returns a Promise of the results.
export function runHostPlan(plan, program, outside, variables, device) {
    takeExternal(plan, outside, device);
    let pending;
    try {
        pending = runSteps(plan.steps, 0);
    } catch (error) {
        letGo(plan);
        throw error;
    }
    if (pending === null) {
        return finishHostPlan(plan, program, variables);
    }
    return pending.then(() => finishHostPlan(plan, program, variables), (error) => {
        letGo(plan);
        throw error;
    });
}

// Runs steps from `from` on, at once until one returns a Promise; then null, or a Promise of the
// rest, run after it.
function runSteps(steps, from) {
    for (let index = from; index < steps.length; index++) {
        const pending = steps[index]();
        if (pending !== undefined) {
            return pending.then(() => runSteps(steps, index + 1));
        }
    }
    return null;
}

// A run's results and its variables' new values, once its steps are done.
function finishHostPlan(plan, program, variables) {
    let results;
    let updates;
    try {
        // Results are copied out: the buffers they are in are used again by the next run.
        results = program.fetches.map((index) => {
            const { data, shape, dtype } = plan.data[index];
            return new Tensor(data.slice(), [...shape], { dtype });
        });
        // Every new value is taken before any variable changes: an assigned value may be
        // another variable's current data.
        updates = program.assigns.map(({ variable, value }) => [variable, plan.data[value].data.slice()]);
    } finally {
        letGo(plan);
    }
    for (const [variable, data] of updates) {
        variables.set(variable, data);
    }
    return results;
}

// The plan does not hold on to what was fed.
function letGo(plan) {
    for (const record of plan.data) {
        if (!record.owned) {
            record.data = record.constant;
        }
    }
}
