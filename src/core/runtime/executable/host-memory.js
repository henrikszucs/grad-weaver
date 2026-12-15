// The memory of a host plan on a device whose kernels address a memory of their own ("wasm", whose
// WebAssembly kernels read and write only its WebAssembly memory): every value that a kernel can
// read must be in that memory. The plan's own buffers are; constants are copied in when the plan
// is prepared, inputs and variables kept elsewhere (a store in plain host memory) when it runs,
// into regions of the plan ("staging"). Also: making a plan's typed arrays again after the
// device's memory has grown (see host-run.js).

import { getDType } from "../../dtype/index.js";
import { sizeOf } from "../../graph/shape.js";
import { inPlaceNow } from "./host-in-place.js";

/** True if values must be in the device's memory for its kernels (the device has contains()). */
export const needsOperandsInMemory = (device) => typeof device.contains === "function";

/**
 * Prepares what a plan on such a device copies into its memory: its constants, now, into arrays
 * from `newArray(type, length)` (which returns { array, buffer, type, length } of the plan's
 * memory), and a region for each of its inputs, for the runs to copy into. Variables get one at
 * the first run that needs it (see takeExternal()). Returns the staging regions: value ->
 * { buffer, type, length }.
 */
export function stageOperands(values, data, used, external, newArray) {
    for (const index of used) {
        const record = data[index];
        if (values[index].kind === "constant") {
            const { constructor, length } = record.constant;
            record.data = newArray(constructor, length).array;
            record.data.set(record.constant);
            record.owned = true;
        }
    }
    const staging = new Map();
    for (const index of external) {
        if (values[index].kind === "input") {
            staging.set(index, newArray(getDType(values[index].dtype).array, sizeOf(data[index].shape)));
        }
    }
    return staging;
}

// A typed array over a value's staging region, holding `value`, allocated on first use.
function staged(plan, index, value, device) {
    let entry = plan.staging.get(index);
    if (entry === undefined) {
        const buffer = device.allocate(value.byteLength);
        plan.buffers.push(buffer);
        entry = { buffer, "type": value.constructor, "length": value.length };
        plan.staging.set(index, entry);
    }
    const array = device.arrayOf(entry.buffer, entry.type, entry.length);
    array.set(value);
    return array;
}

/**
 * Gives the values from outside the step (see outsideValues() in host-run.js) to the plan's
 * records, copied into the device's memory where its kernels need them there, and makes the plan's
 * arrays again if the memory has grown. A variable store that allocates a variable when it is
 * first read, or a first copy, may grow the memory, which makes the arrays taken before stale:
 * then they are all taken again. `reserve()`, if given, runs first: it has the store give the
 * variables that the run assigns their memory now, for the same reason; with it, the run's store
 * copies what it is given, and the values assigned in place are the variables' own arrays
 * (host-in-place.js). Before all that, a device
 * that put something off until no step runs does it (`settle()`: "wasm" grows its memories).
 */
export function takeExternal(plan, outside, device, reserve = null) {
    const copies = plan.staging !== null;
    device.settle?.();
    let generation;
    do {
        generation = device.generation;
        reserve?.();
        for (const index of plan.external) {
            const value = outside.get(index)();
            plan.data[index].data = copies && !device.contains(value) ? staged(plan, index, value, device) : value;
        }
        inPlaceNow(plan, device, reserve !== null);
    } while (generation !== device.generation);
    refreshArrays(plan, device);
}

// Makes the plan's typed arrays again if the device's memory has grown since they were made.
function refreshArrays(plan, device) {
    const { generation } = device;
    if (plan.generation === generation) {
        return;
    }
    const fresh = new Map(plan.arrays.map(({ array, buffer, type, length }) => [array, device.arrayOf(buffer, type, length)]));
    for (const record of [...plan.data, ...plan.scratch]) {
        if (record.owned) {
            record.data = fresh.get(record.data);
        }
    }
    plan.arrays = plan.arrays.map((entry) => ({ ...entry, "array": fresh.get(entry.array) }));
    plan.generation = generation;
}
