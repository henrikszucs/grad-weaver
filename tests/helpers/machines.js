// Machines of a given speed for the tests of distribution: a resource of this process offered over a
// channel (gw.backend.offerResources) that holds each step's answer back as long as a machine of
// that speed would compute. Its real work takes next to no time beside that, and the waiting does
// not hold the thread, so several such machines compute at the same time, as real ones do.

import { setTimeout as wait } from "node:timers/promises";
import { decodeMessage } from "../../src/backend/remote/messages.js";
import gw from "../../src/index.js";

/**
 * A "remote" resource of a machine that takes `fixed` seconds for a step and `each` more per
 * sample, added with `timeout` if given. Resolves to { id, steps, lose(), remove() }: the
 * resource, the steps it ran by name, the end of its connection, and the removal of both sides'
 * resources.
 */
export async function machine({ fixed = 0, each = 0, backend = "js", timeout = undefined } = {}) {
    const ends = [];
    const steps = {};
    // Request number -> the seconds its answer is held back.
    const held = new Map();
    let answers = Promise.resolve();
    const header = (bytes) => {
        const { "header": read, tensors } = decodeMessage(bytes);
        tensors.forEach((tensor) => tensor.dispose());
        return read;
    };
    ends.push(new gw.backend.Channel({ "send": (bytes) => {
        const { type, id, step, batch } = header(bytes);
        if (type === "run") {
            steps[step] = (steps[step] ?? 0) + 1;
            held.set(id, step === "update" || step === "metrics" ? 0 : fixed + each * batch);
        }
        setImmediate(() => ends[1].receive(bytes));
    } }));
    ends.push(new gw.backend.Channel({ "send": (bytes) => {
        const seconds = held.get(header(bytes).re) ?? 0;
        answers = answers.then(() => (seconds > 0 ? wait(1000 * seconds) : null)).then(() => {
            if (!ends[0].closed) {
                ends[0].receive(bytes);
            }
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
