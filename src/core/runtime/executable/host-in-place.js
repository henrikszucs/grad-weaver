// In-place updates on a device whose memory is host memory and holds the variables ("wasm", whose
// store copies what it is given: MemoryVariableStore): an assignment whose value a fused unit
// computes, after every other reader of the variable, has the unit write the new value into the
// variable's own memory, as in-place.js does on a device with memory of its own. Otherwise the
// value goes to a buffer of the plan, which the store then copies: for an optimizer's update
// that is a buffer and a copy for every weight and every moment (GPT-2 small with AdamW: 1.5 GB
// of a step's 3.6, which made the step need a second WebAssembly memory). A fused unit reads
// element i of each input before it writes element i of its outputs (js/emit.js, wasm's
// elementwise-text.js: the stores end an element's code), and an element belongs to one thread,
// so a unit may read the variable it writes where it reads it element by element.

import { getDType } from "../../dtype/index.js";
import { sameShape } from "../../graph/shape.js";

/**
 * The assignments of a host plan that can be made in place: assigned value -> the value of the
 * variable's read in the step. Whether a run does make them so depends on its variable store
 * (inPlaceNow()).
 */
export function hostInPlace({ values, instructions, fetches, assigns }) {
    const assigned = assigns.map(({ value }) => value);
    const result = new Map();
    for (const { variable, value } of assigns) {
        const position = instructions.findIndex((unit) => unit.fused && unit.outputs.includes(value));
        const read = values.findIndex((entry) => entry.kind === "variable" && entry.name === variable);
        // A value that two variables take, or that the step returns, stays a value of the plan.
        if (position < 0 || read < 0 || assigned.indexOf(value) !== assigned.lastIndexOf(value) || fetches.includes(value)) {
            continue;
        }
        // The unit writes what the variable holds: the same elements, of the same dtype.
        if (values[read].dtype !== values[value].dtype || !sameShape(values[read].shape, values[value].shape)) {
            continue;
        }
        // The old value is not wanted afterwards (returned, another variable's new value, read
        // by a later unit), nor seen through a view, which is not read element by element.
        const late = instructions.some((other, at) => other.inputs.includes(read) && (at > position || other.passthrough));
        if (late || fetches.includes(read) || assigned.includes(read)) {
            continue;
        }
        result.set(value, read);
    }
    return result;
}

/**
 * For a run of `plan`, once the values from outside are taken: gives each value that can be
 * assigned in place the variable's own array to write into, where the run's store copies what
 * it is given (`direct`), the step reads the variable where the store keeps it (not a copy
 * staged in the device's memory) and the store keeps it as the unit writes it; otherwise a buffer of the plan, allocated the first time
 * (which may grow the device's memory: the caller looks at its generation).
 */
export function inPlaceNow(plan, device, direct) {
    for (const [index, read] of plan.inPlace) {
        const record = plan.data[index];
        const variable = plan.data[read].data;
        record.inPlace = direct && !plan.staging?.has(read) && variable.constructor === getDType(record.dtype).array;
        if (record.inPlace) {
            record.data = variable;
            continue;
        }
        let entry = plan.spare.get(index);
        if (entry === undefined) {
            const buffer = device.allocate(variable.byteLength);
            plan.buffers.push(buffer);
            entry = { buffer, "type": variable.constructor, "length": variable.length };
            plan.spare.set(index, entry);
        }
        record.data = device.arrayOf(entry.buffer, entry.type, entry.length);
    }
}
