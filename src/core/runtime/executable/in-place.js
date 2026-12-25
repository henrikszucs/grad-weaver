// In-place updates on a device with memory of its own: an assignment whose value a fused unit on
// the device computes, after every other reader of the variable, has the unit write the new value
// into the variable's own buffer. Otherwise the value goes to a buffer of the plan, which the
// variable store then copies (DeviceVariableStore.setDevice()). The unit reads the variable's
// old value through the binding it writes (an alias), since WebGPU does not bind a buffer twice
// in a dispatch where one of the two writes; it reads each element before it writes it.

import { DEVICE } from "../../compiler/placement.js";

/**
 * The assignments of a plan made in place: [{ variable, index, unit, read }], where `index` is
 * the assigned value, `unit` the fused unit on the device that computes it, and `read` the value
 * of the variable's read in the step, or -1.
 * - order:         the units in the order in which they run; sides: where each runs (sides.js)
 * - deviceAssigns: the assignments on the device, { variable, index, staging }
 * - rootOf(index): the value whose memory a value shares (see lastUses() in memory.js)
 * - kept:          the fetches that stay on the device, copied at the end of the step: a
 *                  variable's read among them keeps the variable's buffer as it was until then
 */
export function inPlaceAssigns(program, order, sides, deviceAssigns, rootOf, kept) {
    const { values } = program;
    const assigned = deviceAssigns.map(({ index }) => index);
    // Reads of variables that another assignment copies aside at the end of the step (a swap),
    // after the work that would have written them in place.
    const copied = new Set(deviceAssigns.filter(({ staging }) => staging !== null).map(({ index }) => rootOf(index)));
    const result = [];
    for (const { variable, index, staging } of deviceAssigns) {
        // A value that is itself a variable's buffer, or that two variables take, stays apart.
        if (staging !== null || assigned.indexOf(index) !== assigned.lastIndexOf(index)) {
            continue;
        }
        const position = order.findIndex((unit) => unit.fused && unit.outputs.includes(index));
        const unit = order[position];
        if (unit === undefined || sides.locationOf(unit) !== DEVICE) {
            continue;
        }
        // Every other reader of the variable runs before the unit (reads see the values at the
        // start of the step), and none reads it through a view (a reshape), which would not read
        // it element by element.
        const read = values.findIndex((value) => value.kind === "variable" && value.name === variable);
        const late = order.some((other, at) => other.inputs.includes(read) && (at > position || other.passthrough));
        if (read >= 0 && (late || copied.has(read) || kept.has(read))) {
            continue;
        }
        // A reduction of a group's work reads many elements for each it writes: not in place
        // where it reads the variable itself.
        if ((unit.reduction || unit.statistics) && unit.inputs.includes(read)) {
            continue;
        }
        result.push({ variable, index, unit, read });
    }
    return result;
}

// The aliases of a fused unit that makes assignments in place: read value -> assigned value,
// where the unit reads the variable it assigns.
export function aliasesOf(unit, inPlace) {
    return new Map(inPlace.filter((entry) => entry.unit === unit && unit.inputs.includes(entry.read)).map(({ read, index }) => [read, index]));
}
