// Machines of a given speed for the tests of distribution: a resource of this process offered over a
// channel (gw.backend.offerResources) that holds each step's answer back as long as a machine of
// that speed would compute. Its real work takes next to no time beside that, and the waiting does
// not hold the thread, so several such machines compute at the same time, as real ones do. The
// answer says it was handled that much longer ("seconds", protocol 3), as a real machine's would.
// What the library measures of them follows the computer's load, unless a test gives it their own
// clock (machineClock()).

import { setImmediate as yieldTurn, setTimeout as timer } from "node:timers/promises";
import { decodeMessage } from "../../src/backend/remote/messages.js";
import gw from "../../src/index.js";
import { direction } from "./links.js";

// The real clock, by which machines wait, also while the library has their own.
const realNow = performance.now.bind(performance);
// The machines' clock while a test gives it to the library: { ms }, or null.
let machinesTime = null;

/**
 * Gives the library the machines' clock in place of performance.now(), until restore(): a clock
 * that moves only when a machine answers a step, to the time that machine has it done, computing
 * one step after another, each from when it was sent, for as long as `fixed` and `each` say. What
 * the library measures of machines is then what the test gave them, however loaded the computer
 * is (a busy thread made a share look twice as long); they still wait by the real clock, so that
 * which one answers first is as before. A link's time (`network`) and this process's own work
 * count nothing on it.
 */
export function machineClock() {
    machinesTime = { "ms": realNow() };
    Object.defineProperty(performance, "now", { "value": () => machinesTime.ms, "configurable": true, "writable": true });
    return {
        "restore": () => {
            delete performance.now;
            machinesTime = null;
        }
    };
}

// Waits `ms` milliseconds, exactly: timers are coarse (15.6 ms steps on Windows), so a timer waits
// until shortly before, and the rest is yielding until it is time.
async function wait(ms) {
    const until = realNow() + ms;
    if (ms > 20) {
        await timer(ms - 20);
    }
    while (realNow() < until) {
        await yieldTurn();
    }
}

// An answer's bytes with `extra` seconds more in its header's "seconds".
function slower(bytes, extra) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const length = view.getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + length)));
    const text = new TextEncoder().encode(JSON.stringify({ ...header, "seconds": (header.seconds ?? 0) + extra }));
    const result = new Uint8Array(4 + text.length + bytes.length - 4 - length);
    new DataView(result.buffer).setUint32(0, text.length, true);
    result.set(text, 4);
    result.set(bytes.subarray(4 + length), 4 + text.length);
    return result;
}

/**
 * A "remote" resource of a machine that takes `fixed` seconds for a step and `each` more per
 * sample, behind a link of `network` ({ bandwidth, latency }, tests/helpers/links.js; default:
 * none), added with `timeout` if given. `madds`: the seconds a multiply-add of the products that
 * measure a resource's speed takes there (distribution/measure.js), for a machine that measures slow. Resolves to { id, steps, lose(), remove() }: the
 * resource, the steps it ran by name, the end of its connection, and the removal of both sides'
 * resources.
 */
export async function machine({ fixed = 0, each = 0, backend = "js", timeout = undefined, network = { "bandwidth": Infinity, "latency": 0 }, madds = 0 } = {}) {
    const ends = [];
    const steps = {};
    // Request number -> the seconds its answer is held back, and the machines' time it was sent.
    const held = new Map();
    const sent = new Map();
    // The machines' time this one has its steps done.
    let done = 0;
    let answers = Promise.resolve();
    const header = (bytes) => {
        const { "header": read, tensors } = decodeMessage(bytes);
        tensors.forEach((tensor) => tensor.dispose());
        return read;
    };
    const toMachine = direction((bytes) => ends[1].closed || ends[1].receive(bytes), network);
    const toTrainer = direction((bytes) => ends[0].closed || ends[0].receive(bytes), network);
    ends.push(new gw.backend.Channel({ "send": (bytes) => {
        const { type, id, step, batch } = header(bytes);
        if (type === "run") {
            steps[step] = (steps[step] ?? 0) + 1;
            const side = /^product(\d+)$/.exec(step)?.[1];
            held.set(id, step === "update" || step === "metrics" ? 0 : fixed + each * batch + (side === undefined ? 0 : Number(side) ** 3 * madds));
            sent.set(id, machinesTime?.ms);
        }
        const copy = bytes.slice();
        setImmediate(() => toMachine(copy));
    } }));
    ends.push(new gw.backend.Channel({ "send": (bytes) => {
        const { re } = header(bytes);
        const seconds = held.get(re) ?? 0;
        const copy = seconds > 0 ? slower(bytes, seconds) : bytes.slice();
        answers = answers.then(() => (seconds > 0 ? wait(1000 * seconds) : null)).then(() => {
            if (machinesTime !== null && seconds > 0) {
                done = Math.max(done, sent.get(re) ?? machinesTime.ms) + 1000 * seconds;
                machinesTime.ms = Math.max(machinesTime.ms, done);
            }
            toTrainer(copy);
        });
    } }));
    const offered = await gw.backend.addResource({ backend });
    gw.backend.offerResources(ends[1], { "resources": [offered] });
    const id = await gw.backend.addResource({ "backend": "remote", "options": { "channel": ends[0], "resource": offered, ...(timeout === undefined ? {} : { timeout }) } });
    return {
        id, steps,
        "lose": () => ends[0].close("unplugged"),
        "remove": async () => {
            await gw.backend.removeResource(id);
            await gw.backend.removeResource(offered);
        }
    };
}
