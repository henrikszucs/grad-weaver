// The run of a step on a device with memory of its own (a GPU): its prepared plan (device-plan.js)
// runs phase by phase, moving values between the host and the device, and gives the variables
// their new values on the side that computed them. Steps on one device take turns; a step's turn
// ends once its last work is sent, so that the next step's work reaches the device while this
// step's results are read back.

import { sizeOf } from "../../graph/shape.js";
import { Tensor } from "../../tensor.js";
import { feedValue } from "../step.js";
import { requireDeviceVariables } from "./steps.js";

// Device -> the turn of the last step started on it. Steps on a device with memory of its own
// take turns: a step that waits for the device between two phases must not let another step
// change the variables it is reading. So do steps on a CPU device whose threads are waited for
// asynchronously (index.js run()); on any other CPU device, a step runs from start to end
// without waiting.
const turns = new WeakMap();

// Device -> the last turn taken in a chain of turns on it (`turns`, or `tails` below).
function takeTurn(chain, device) {
    const previous = chain.get(device) ?? Promise.resolve();
    let done;
    chain.set(device, new Promise((resolve) => {
        done = resolve;
    }));
    return { previous, done };
}

// Runs `work(release)` once the steps started earlier on the device have ended their turns, and
// returns what it returns. Its turn ends when it ends, or earlier, when it calls release(). That
// also keeps two runs of one executable from using its buffers at the same time.
export async function inTurn(device, work) {
    const { previous, done } = takeTurn(turns, device);
    try {
        await previous;
        return await work(done);
    } finally {
        done();
    }
}

// Device -> the last of the steps that ended their turns early: what each does after its turn
// (read back its results, host work, its variables on the host) runs after the step before it
// has done so, in the order of the turns. Two such steps can have their results at once, and a
// step waits for variables that it reads after its turn.
const tails = new WeakMap();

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
 * - release(): ends the step's turn (see inTurn()) at the submit where the plan allows it
 *   (plan.endsTurn): the results that the host has by then are copied, the variables on the host
 *   whose new values it has take them, and the plan lets go of everything but the values it sets
 *   afterwards. The variables that only later host work reads are read after the submit.
 */
export async function runDevicePlan(plan, program, fed, variables, device, release = () => {}) {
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
    try {
        // The device compiles the kernels of a new plan side by side (see the webgpu device).
        await device.compiled?.();
        for (const [index, data] of fed) {
            host[index].data = data;
        }
        for (const index of plan.variablesOnDevice) {
            onDevice[index].data = variables.deviceData(values[index].name);
        }
        for (const { variable, index } of plan.inPlace) {
            onDevice[index].data = variables.deviceData(variable);
        }
        for (const index of plan.variablesOnHost) {
            if (!later.has(index)) {
                host[index].data = await variables.hostData(values[index].name);
            }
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
                const sent = device.submit();
                if (position === endsTurn?.phase) {
                    early = fetches.map((index) => (later.has(index) ? null : host[index].data.slice()));
                    assignOnHost(plan, variables, host, before);
                    letGo(before);
                    tail = takeTurn(tails, device);
                    release();
                }
                await sent;
                const arrays = await Promise.all(reads);
                await tail?.previous;
                phase.downloads.forEach((index, read) => {
                    host[index].data = arrays[read];
                });
                if (position === endsTurn?.phase) {
                    for (const index of endsTurn.deferred) {
                        host[index].data = await variables.hostData(values[index].name);
                    }
                }
            }
        }
        const results = fetches.map((index, position) => {
            const { data, shape, dtype } = host[index];
            return new Tensor(early?.[position] ?? data.slice(), [...shape], { dtype });
        });
        assignOnHost(plan, variables, host, early === null ? () => true : (index) => later.has(index));
        return results;
    } finally {
        letGo(early === null ? () => true : (index) => index !== null && later.has(index));
        tail?.done();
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
