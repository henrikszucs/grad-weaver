// The phases of a step on a device with memory of its own, and what moves between the host and
// the device. A phase runs its host work, writes the values the device needs, queues its device
// work and sends it. The step waits for the device only at the end of a phase, where host work
// of the next phase needs a value that the device computed, and at its end, for its results.

import { getDType } from "../../dtype/index.js";
import { DEVICE, HOST } from "../../compiler/placement.js";
import { outputsOf } from "./units.js";

/**
 * When each unit runs. A unit runs in the first phase in which its inputs are ready on its
 * side. A value computed on the device reaches the host one phase later; one computed on the
 * host reaches the device in the same phase, because host work runs first.
 * - units:  the units that run, in the program's order
 * - origin: where each value comes from: "constant", "input", "variable", HOST or DEVICE
 * - sides:  where each unit runs (sides.js)
 * Returns { phases, phaseOf, ready, order, endOf }:
 * - phases:  [{ host, uploads, device, downloads, sends }], with empty lists to fill
 * - phaseOf: unit -> its phase; ready: value -> the phase in which it is computed
 * - order:   the units in the order in which they run; endOf: phase -> its last position there
 */
export function planPhases(units, origin, sides) {
    const ready = new Array(origin.length).fill(0);
    const phaseOf = new Map();
    let last = 0;
    for (const unit of units) {
        const side = sides.locationOf(unit);
        let phase = 0;
        for (const input of unit.inputs) {
            if (origin[input] === HOST || origin[input] === DEVICE) {
                phase = Math.max(phase, ready[input] + (origin[input] === DEVICE && side === HOST ? 1 : 0));
            }
        }
        phaseOf.set(unit, phase);
        last = Math.max(last, phase);
        outputsOf(unit).forEach((output) => {
            ready[output] = phase;
        });
    }
    const phases = Array.from({ "length": last + 1 }, () => ({ "host": [], "uploads": [], "device": [], "downloads": [], "sends": false }));
    // Within a phase, host work runs first; otherwise the program's order is kept.
    const order = units
        .map((unit, position) => ({ unit, position, "phase": phaseOf.get(unit), "side": sides.locationOf(unit) === HOST ? 0 : 1 }))
        .sort((a, b) => a.phase - b.phase || a.side - b.side || a.position - b.position)
        .map(({ unit }) => unit);
    const endOf = [];
    order.forEach((unit, position) => {
        endOf[phaseOf.get(unit)] = position;
    });
    return { phases, phaseOf, ready, order, endOf };
}

/**
 * What moves between the host and the device. A value that one side uses and the other has is
 * uploaded in the phase that computes it (an input: the first phase), or read back at the end
 * of that phase; constants are written once, when the plan is prepared. Adds the uploads and
 * the downloads to the phases (see planPhases()).
 * The fetches go to the host, or, with `keep`, stay on the device where it can hold them
 * (device-run.js copies them into tensors of their own).
 * Returns { deviceAssigns, hostAssigns, variablesOnHost, variablesOnDevice, written, hostInputs,
 * kept, inPlaceInputs, codeReads }:
 * - the assignments on each side, { variable, index, staging: null }: each takes its value from
 *   the side that computed it
 * - the variables read on each side
 * - written: the values written to the device (constants, inputs and results of the host)
 * - hostInputs: the inputs that the host reads
 * - kept: the fetches that stay on the device
 * - inPlaceInputs: the inputs fed on the device (sides.fedOnDevice) that the device reads, which
 *   it reads where they are, as it reads variables (device-run.js): not written
 * - codeReads: the fetches read back as codes (codeReadsOf())
 */
export function planTransfers(program, units, origin, { phases, ready }, sides, keep = false) {
    const { values, fetches, assigns } = program;
    const { device } = sides.onDevice;
    const kept = new Set(keep ? fetches.filter((index) => device.canStore(values[index].dtype)) : []);
    const needHost = new Set(fetches.filter((index) => !kept.has(index)));
    const needDevice = new Set(kept);
    for (const unit of units) {
        unit.inputs.forEach((input) => (sides.locationOf(unit) === HOST ? needHost : needDevice).add(input));
    }
    // An assignment takes its value from the side that computed it.
    const deviceAssigns = [];
    const hostAssigns = [];
    for (const { variable, value } of assigns) {
        const fromDevice = origin[value] === DEVICE || (origin[value] === "variable" && device.canStore(values[value].dtype));
        (fromDevice ? deviceAssigns : hostAssigns).push({ variable, "index": value, "staging": null });
        (fromDevice ? needDevice : needHost).add(value);
    }

    const variablesOnHost = [];
    const variablesOnDevice = [];
    const written = [];
    const inPlaceInputs = [];
    values.forEach((value, index) => {
        const from = origin[index];
        if (from === "input" && needDevice.has(index) && sides.fedOnDevice.has(value.name)) {
            inPlaceInputs.push(index);
        } else if (from === "variable") {
            if (needHost.has(index)) {
                variablesOnHost.push(index);
            }
            if (needDevice.has(index)) {
                variablesOnDevice.push(index);
            }
        } else if ((from === "input" || from === HOST || from === "constant") && needDevice.has(index)) {
            written.push(index);
            if (from !== "constant") {
                phases[from === "input" ? 0 : ready[index]].uploads.push(index);
            }
        } else if (from === DEVICE && needHost.has(index)) {
            phases[ready[index]].downloads.push(index);
        }
    });
    const hostInputs = new Set([...needHost].filter((index) => origin[index] === "input"));
    const codeReads = codeReadsOf(program, units, origin, sides, { hostAssigns, kept });
    return { deviceAssigns, hostAssigns, variablesOnHost, variablesOnDevice, written, hostInputs, kept, inPlaceInputs, codeReads };
}

/**
 * The fetches computed on the device and read back for nothing else on the host (no host unit's
 * input, no variable's new value there), of a packed dtype that the device stores as itself
 * (storageDType(): bfloat16 on "vulkan" and "cuda"): read as the codes the device holds, which
 * their tensors take as they are (device-run.js), not as numbers that the host packs again
 * (docs/plans/done/2026-12-29-faster-bfloat16-starts.md).
 */
function codeReadsOf({ values, fetches }, units, origin, sides, { hostAssigns, kept }) {
    const { device } = sides.onDevice;
    const others = new Set(hostAssigns.map(({ index }) => index));
    for (const unit of units) {
        if (sides.locationOf(unit) === HOST) {
            unit.inputs.forEach((input) => others.add(input));
        }
    }
    const asCodes = (dtype) => getDType(dtype).packed !== null && device.storageDType?.(dtype) === getDType(dtype).name;
    return new Set(fetches.filter((index) => origin[index] === DEVICE && !kept.has(index) && !others.has(index) && asCodes(values[index].dtype)));
}

// Assignments on the device go with the last phase that has device work, so that host work at
// the end of the step does not need another round trip. Marks the phases that send work to the
// device (or read from it), and returns the phase of the assignments.
export function finishPhases(phases, deviceAssigns) {
    const withDeviceWork = phases.map((phase, number) => (phase.device.length > 0 ? number : -1)).filter((number) => number >= 0);
    const assignPhase = withDeviceWork.at(-1) ?? phases.length - 1;
    phases.forEach((phase, number) => {
        phase.sends = phase.device.length > 0 || phase.downloads.length > 0 || (number === assignPhase && deviceAssigns.length > 0);
    });
    return assignPhase;
}

/**
 * The values that host work computes after the first phase with work of the device or a read from
 * it: where a run ends its turn early (turnEndOf()), its last host work, during which the next run
 * computes the values before its own submit. The two must not share arrays (device-plan.js).
 */
export function computedAfterDevice(units, phases, phaseOf, sides) {
    const reads = phases.findIndex((phase) => phase.downloads.length > 0);
    const first = units.reduce((least, unit) => (sides.locationOf(unit) === HOST ? least : Math.min(least, phaseOf.get(unit))), reads < 0 ? Infinity : reads);
    return new Set(units.filter((unit) => sides.locationOf(unit) === HOST && phaseOf.get(unit) > first).flatMap(outputsOf));
}

/**
 * Where a run of the plan may end its turn on the device early (see inTurn() in ../turns.js):
 * at the submit of the plan's one phase that sends work, if the host work after it reads only
 * values read back at that submit, values that host work computes, constants, and variables
 * that only the host holds and only that host work reads (a metric's sums: float64, which a GPU
 * may not hold, or accumulators that placement updates on the host), which the run then reads
 * after the submit. A variable that host work after the submit gives a new value
 * must be such a variable, and one read after the submit is given no value at it. The next step may then run up to its own submit, which changes
 * inputs, the other variables and the values computed before it, while this one waits for its
 * results; the host work after the submits of the two runs in their order.
 * - variablesOnDevice: the variables read on the device
 * - canStore(dtype):   true for a dtype the device can hold
 * Returns null, or { phase, later, deferred }: the phase, the values whose host records the run
 * sets after the submit, and the variables among them, which it reads then.
 */
export function turnEndOf(phases, units, phaseOf, origin, { values, hostAssigns, variablesOnDevice, canStore }) {
    // A variable only the host holds: of a dtype the device cannot hold, or given its value on the
    // host (an accumulator, which placement updates there: compiler/placement.js).
    const assignedOnHost = new Set(hostAssigns.map(({ variable }) => variable));
    const hostOnly = (index) => !canStore(values[index].dtype) || assignedOnHost.has(values[index].name);
    const sending = phases.flatMap((phase, number) => (phase.sends ? [number] : []));
    if (sending.length !== 1) {
        return null;
    }
    const [phase] = sending;
    // The values read up to the submit, on either side.
    const early = new Set(variablesOnDevice);
    for (const unit of units) {
        if (phaseOf.get(unit) <= phase) {
            unit.inputs.forEach((input) => early.add(input));
        }
    }
    const later = new Set(phases[phase].downloads);
    const deferred = new Set();
    for (const unit of units) {
        if (phaseOf.get(unit) <= phase) {
            continue;
        }
        for (const input of unit.inputs) {
            if (later.has(input) || origin[input] === "constant") {
                continue;
            }
            // A value kept between runs (kept-work.js) is read in the turn: the next step may work it
            // out again in its own.
            if (origin[input] !== "variable" || early.has(input) || !hostOnly(input) || values[input].kept) {
                return null;
            }
            deferred.add(input);
            later.add(input);
        }
        outputsOf(unit).forEach((output) => later.add(output));
    }
    const readEarly = (name) => values.some((value, index) => value.kind === "variable" && value.name === name && early.has(index));
    if (hostAssigns.some(({ variable, index }) => later.has(index) && readEarly(variable))) {
        return null;
    }
    // A variable read after the submit must still hold the value of the step's start then: not one
    // that the step gives a value it has at the submit, which is assigned there.
    const readLate = new Set([...deferred].map((index) => values[index].name));
    if (hostAssigns.some(({ variable, index }) => !later.has(index) && readLate.has(variable))) {
        return null;
    }
    return { phase, later, deferred };
}
