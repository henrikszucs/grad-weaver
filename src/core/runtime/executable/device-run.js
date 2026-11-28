// The run of a step on a device with memory of its own (a GPU): its prepared plan (device-plan.js)
// runs phase by phase, moving values between the host and the device, and gives the variables
// their new values on the side that computed them. Steps on one device take turns.

import { sizeOf } from "../../graph/shape.js";
import { Tensor } from "../../tensor.js";
import { feedValue } from "../step.js";
import { requireDeviceVariables } from "./steps.js";

// Device -> the last step started on it. Steps on a device with memory of its own take turns:
// a step that waits for the device between two phases must not let another step change the
// variables it is reading. (On "js", a step runs from start to end without waiting.)
const turns = new WeakMap();

// Runs `work` once the steps started earlier on the device have ended, and returns what it
// returns. That also keeps two runs of one executable from using its buffers at the same time.
export async function inTurn(device, work) {
    const previous = turns.get(device) ?? Promise.resolve();
    let done;
    const turn = new Promise((resolve) => {
        done = resolve;
    });
    turns.set(device, turn);
    try {
        await previous;
        return await work();
    } finally {
        done();
    }
}

// The data fed to the step's inputs, by value. Checked before anything is prepared, so that a
// missing or misshapen input is reported as such; so is the variable store.
export function deviceFeeds(program, feeds, variables) {
    const fed = new Map();
    program.values.forEach((value, index) => {
        if (value.kind === "input") {
            fed.set(index, feedValue({ "attrs": value }, feeds[value.name]).data);
        } else if (value.kind === "variable") {
            requireDeviceVariables(variables, value.name);
        }
    });
    if (program.assigns.length > 0) {
        requireDeviceVariables(variables, program.assigns[0].variable);
    }
    return fed;
}

/**
 * Runs a prepared plan with the data fed to it (see deviceFeeds()). Returns a Promise of one new
 * Tensor per fetch, and gives the assigned variables their new values.
 * - variables: a DeviceVariableStore, or a store made from one with withOwn()
 */
export async function runDevicePlan(plan, program, fed, variables, device) {
    const { values, fetches } = program;
    const { host, phases } = plan;
    const onDevice = plan.device;
    try {
        for (const [index, data] of fed) {
            host[index].data = data;
        }
        for (const index of plan.variablesOnDevice) {
            onDevice[index].data = variables.deviceData(values[index].name);
        }
        for (const index of plan.variablesOnHost) {
            host[index].data = await variables.hostData(values[index].name);
        }
        for (let position = 0; position < phases.length; position++) {
            const phase = phases[position];
            phase.host.forEach((step) => step());
            for (const index of phase.uploads) {
                device.write(onDevice[index].data, host[index].data, values[index].dtype);
            }
            phase.device.forEach((step) => step());
            if (position === plan.assignPhase) {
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
                const reads = phase.downloads.map((index) => device.read(onDevice[index].data, values[index].dtype, sizeOf(host[index].shape)));
                await device.submit();
                const arrays = await Promise.all(reads);
                phase.downloads.forEach((index, read) => {
                    host[index].data = arrays[read];
                });
            }
        }
        const results = fetches.map((index) => {
            const { data, shape, dtype } = host[index];
            return new Tensor(data.slice(), [...shape], { dtype });
        });
        for (const { variable, index } of plan.hostAssigns) {
            variables.setHost(variable, host[index].data.slice());
        }
        return results;
    } finally {
        // The plan does not hold on to what was fed, read back or taken from variables.
        for (const record of host) {
            if (!record.owned) {
                record.data = record.constant;
            }
        }
        for (const record of onDevice) {
            if (!record.owned) {
                record.data = null;
            }
        }
    }
}
