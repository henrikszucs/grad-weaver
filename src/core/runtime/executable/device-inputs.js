// The inputs of a step on a device with memory of its own (device-run.js): what each is fed, checked
// before the step's turn; those the host reads, read back; and the numbers fed on the host that a
// run need not write again, since its plan's buffer holds them from the run before.

import { sizeOf } from "../../graph/shape.js";
import { feedValue } from "../step.js";
import { requireDeviceVariables } from "./units.js";

// The data fed to the step's inputs, by value: { data, place }, the values on the host, or where
// a tensor on the device is (feedValue()). Checked before anything is prepared, so that a missing
// or misshapen input is reported as such; so is the variable store, and that the inputs of
// `onDevice` (names: the executable's `fedOnDevice`) are fed tensors on the device. `batch`: see
// feedValue().
export function deviceFeeds(program, feeds, variables, device, batch, onDevice = new Set()) {
    const fed = new Map();
    program.values.forEach((value, index) => {
        if (value.kind === "input") {
            const { data, place } = feedValue({ "attrs": value }, feeds[value.name], device, batch);
            if (place === null && onDevice.has(value.name)) {
                throw new TypeError(`Input "${value.name}" is a tensor on the host, but this step reads it on the device it runs on: move it there with to() first.`);
            }
            fed.set(index, { data, place });
        } else if (value.kind === "variable") {
            requireDeviceVariables(variables, value.name);
        }
    });
    if (program.assigns.length > 0) {
        requireDeviceVariables(variables, program.assigns[0].variable);
    }
    return fed;
}

// Reads back the inputs on the device that host work of the plan reads (plan.hostInputs), into
// their host records.
export async function readInputsBack(plan, fed, values, device) {
    const wanted = [...fed].filter(([index, { place }]) => place && plan.hostInputs.has(index)).map(([index]) => index);
    if (wanted.length === 0) {
        return;
    }
    const reads = wanted.map((index) => device.read(fed.get(index).place.buffer, values[index].dtype, sizeOf(plan.host[index].shape)));
    await device.submit();
    const arrays = await Promise.all(reads);
    wanted.forEach((index, k) => {
        plan.host[index].data = arrays[k];
    });
}

// The most values of an input fed on the host that a run compares with what the plan's buffer
// holds from the run before, to write them again only where they changed: a number fed to an eager
// op, or to a Computation, that stays the same from call to call.
const COMPARED = 16;

// True if `data`, the values fed to an input on the host (null for a value that is not fed), are
// those that its record on the device was given last, bit for bit; else remembers them.
export function unchanged(record, data) {
    if (data === null || data.length > COMPARED) {
        return false;
    }
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const last = record.written;
    if (last !== undefined && last.length === bytes.length && last.every((byte, k) => byte === bytes[k])) {
        return true;
    }
    record.written = bytes.slice();
    return false;
}
