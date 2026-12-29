// The run of a step on a device with memory of its own (a GPU): its prepared plan (device-plan.js)
// runs phase by phase, moving values between the host and the device, and gives the variables
// their new values on the side that computed them. Steps on one device take turns; a step's turn
// ends once its last work is sent, so that the next step's work reaches the device while this
// step's results are read back.

import { sizeOf } from "../../graph/shape.js";
import { fromCodes, onResource, Tensor } from "../../tensor/index.js";
import { readInputsBack, unchanged } from "./device-inputs.js";
import { keepResults, makeHanded } from "./kept-results.js";
import { assignedBy, startTail } from "./tails.js";

/**
 * Runs a prepared plan with the data fed to it (see deviceFeeds()). Returns a Promise of one new
 * Tensor per fetch, and gives the assigned variables their new values. An input on the device is
 * copied into the plan's memory, or read where it is (plan.inPlaceInputs), and read back where the
 * host reads it; a result that the plan keeps on the device (plan.kept) is a tensor on `resource`
 * (kept-results.js). With `handOver`, a phase that reads nothing back is sent without waiting for
 * the device's check of its work, which the next wait on the device gives.
 * - variables: a DeviceVariableStore, or a store made from one with withOwn()
 * - release(): ends the step's turn (see inTurn()) at the submit where the plan allows it
 *   (plan.endsTurn): the results that the host has by then are copied, the variables on the host
 *   whose new values it has take them, and the plan lets go of everything but the values it sets
 *   afterwards. The variables that only later host work reads are read after the submit. What a
 *   step does after its turn (its tail, tails.js) runs after the tail of the step before it: two
 *   such steps can have their results at once.
 * Reads see the values at the start of the step: what shares a variable's buffer and is read back
 * or kept (a view of it, or its read with `keep`) is read, or copied aside (plan.aside), before
 * the step's assignments are made.
 */
export async function runDevicePlan(plan, program, fed, variables, { device, resource, handOver = false }, release = () => {}) {
    const { values, fetches } = program;
    const { host, phases, endsTurn } = plan;
    const onDevice = plan.device;
    const later = endsTurn?.later ?? new Set();
    // The plan does not hold on to what was fed, read back or taken from variables. Where the
    // turn ends early, it lets go of the values it sets afterwards only at the end: the next
    // step lets go of the others when its own turn ends, which may be before this step ends.
    const letGo = (which) => {
        host.forEach((record, index) => {
            if (!record.owned && which(index)) {
                record.data = record.constant;
            }
        });
        if (which(null)) {
            for (const record of onDevice) {
                if (!record.owned) {
                    record.data = null;
                }
            }
        }
    };
    const before = (index) => !later.has(index);
    // From an early end of the turn: the results the host had then (null where it had none), and
    // this step's place among the steps that ended their turns early.
    let early = null;
    let tail = null;
    // The values read back in this run into records the plan does not own: fresh arrays, which a
    // result takes as they are (1 MB of shakespeare's scores at batch 64 was copied once more).
    const fresh = new Set();
    // The buffers of packed variables' values given to this run, freed as it ends.
    const unpacked = [];
    // The buffers this run makes for the results it hands over, until the results take them.
    let handed = null;
    let finished = false;
    try {
        // The device compiles the kernels of a new plan side by side (see the webgpu device).
        await device.compiled?.();
        for (const [index, { data }] of fed) {
            host[index].data = data;
        }
        for (const index of plan.inPlaceInputs) {
            onDevice[index].data = fed.get(index).place.buffer;
        }
        handed = makeHanded(plan, values, device);
        await readInputsBack(plan, fed, values, device);
        // A step before this one may have yet to give a variable read here its value (its tail).
        await assignedBy(device, plan.readAtStart);
        // A packed variable is given unpacked, in a buffer of this run's (variables/device-store.js),
        // but to the kernels that unpack it as they load it (packed-reads.js).
        await variables?.unpacking?.([...plan.variablesOnDevice.filter((index) => !plan.packedReads?.has(index)).map((index) => values[index].name), ...plan.inPlace.map(({ variable }) => variable)]);
        for (const index of plan.variablesOnDevice) {
            onDevice[index].data = variables.deviceData(values[index].name, unpacked, plan.packedReads?.has(index) ?? false);
        }
        for (const { variable, index } of plan.inPlace) {
            onDevice[index].data = variables.deviceData(variable, unpacked);
        }
        for (const index of plan.variablesOnHost) {
            if (!later.has(index)) {
                host[index].data = await variables.hostData(values[index].name);
            }
        }
        for (let position = 0; position < phases.length; position++) {
            const phase = phases[position];
            // A step on the fallback resource returns a Promise (fallback.js).
            for (const step of phase.host) {
                const pending = step();
                if (pending instanceof Promise) {
                    await pending;
                }
            }
            for (const index of phase.uploads) {
                const place = fed.get(index)?.place;
                if (place) {
                    device.copy(place.buffer, onDevice[index].data, device.byteLength(values[index].dtype, sizeOf(host[index].shape)));
                } else if (!unchanged(onDevice[index], fed.has(index) ? host[index].data : null)) {
                    device.write(onDevice[index].data, host[index].data, values[index].dtype);
                }
            }
            phase.device.forEach((step) => step());
            // Read as they are now: a view of a variable is read before the variable is assigned. A
            // result that the host reads for nothing else is read as codes where it can be (plan.codeReads).
            const reads = phase.sends ? phase.downloads.map((index) => device.read(onDevice[index].data, values[index].dtype, sizeOf(host[index].shape), plan.codeReads.has(index))) : [];
            if (position === plan.assignPhase) {
                for (const [index, buffer] of plan.aside) {
                    device.copy(onDevice[index].data, buffer, device.byteLength(values[index].dtype, sizeOf(host[index].shape)));
                }
                // Assignments come after the last device work, which is the last that reads
                // the old values. A value that is itself a variable's buffer is copied aside
                // first, so that swaps work.
                for (const { index, staging } of plan.deviceAssigns) {
                    if (staging) {
                        device.copy(onDevice[index].data, staging, device.byteLength(values[index].dtype, sizeOf(host[index].shape)));
                    }
                }
                for (const { variable, index, staging } of plan.deviceAssigns) {
                    variables.setDevice(variable, staging ?? onDevice[index].data);
                }
            }
            if (phase.sends) {
                const sent = device.submit(!handOver || phase.downloads.length > 0);
                if (position === endsTurn?.phase) {
                    early = fetches.map((index) => (later.has(index) ? null : host[index].data.slice()));
                    assignOnHost(plan, variables, host, before);
                    letGo(before);
                    tail = startTail(device, plan.hostAssigns.filter(({ index }) => later.has(index)).map(({ variable }) => variable));
                    release();
                }
                await sent;
                const arrays = await Promise.all(reads);
                await tail?.previous;
                phase.downloads.forEach((index, read) => {
                    host[index].data = arrays[read];
                    if (!host[index].owned) {
                        fresh.add(index);
                    }
                });
                if (position === endsTurn?.phase) {
                    for (const index of endsTurn.deferred) {
                        host[index].data = await variables.hostData(values[index].name);
                    }
                }
            }
        }
        // Without a wait where nothing stays on the device: after a turn that ended early, the next
        // run is at work, and the results are taken before it goes on.
        const buffers = plan.kept.size === 0 ? fetches.map(() => null) : await keepResults(plan, program, device, handOver);
        handed = null;
        const results = fetches.map((index, position) => {
            const { data, shape, dtype } = host[index];
            if (buffers[position] !== null) {
                return onResource({ resource, device, "buffer": buffers[position] }, [...shape], dtype);
            }
            // The first result of a value read back takes its array; any other gets a copy. One read
            // as codes takes them as its storage.
            const taken = early?.[position] ?? (fresh.delete(index) ? data : data.slice());
            return plan.codeReads.has(index) ? fromCodes(taken, [...shape], dtype) : new Tensor(taken, [...shape], { dtype });
        });
        assignOnHost(plan, variables, host, early === null ? () => true : (index) => later.has(index));
        finished = true;
        return results;
    } finally {
        letGo(early === null ? () => true : (index) => index !== null && later.has(index));
        tail?.done();
        unpacked.forEach((buffer) => device.free(buffer));
        handed?.forEach((buffer) => device.free(buffer));
        if (!finished) {
            // What a failed run wrote may not have reached the device: the next one writes again.
            onDevice.forEach((record) => {
                record.written = undefined;
            });
        }
    }
}

// The new values of the variables kept on the host, from the plan's host values: those whose
// values pass `which(index)`.
function assignOnHost(plan, variables, host, which) {
    for (const { variable, index } of plan.hostAssigns) {
        if (which(index)) {
            variables.setHost(variable, host[index].data.slice());
        }
    }
}
