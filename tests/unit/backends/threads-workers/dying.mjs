// A worker of a pool that ends by itself when told to, for tests/unit/backends/threads-workers.test.js: the
// library's worker (which pool.js holds), and a listener that hears the pool's messages before it:
// a value shared as "die now" ends the thread at once, one shared as "die in the next job" when
// the next job arrives.

import { parentPort } from "node:worker_threads";
import "../../../../src/backend/cpu/threads/pool.js";

let armed = false;
parentPort.on("message", (message) => {
    if (message.share?.[0] === "die now" || (armed && message.kind !== undefined)) {
        process.exit(7);
    }
    armed ||= message.share?.[0] === "die in the next job";
});
