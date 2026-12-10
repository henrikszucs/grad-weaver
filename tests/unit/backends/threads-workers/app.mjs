// An application that adds a resource with threads as it starts, for tests/unit/backends/threads-workers.test.js,
// which bundles it with the library into one file, as an application's bundler does, and runs it:
// the workers of the resource then start on that file, the application's. It writes what it does
// to the file APP_LOG names: "start" each time its code runs, "added <threads>" or "refused
// <why>". APP_BACKEND is the resource's backend, APP_WORKER_URL its workerUrl option (or empty),
// and APP_LINES the lines it waits for before it removes the resource (so that every worker's
// run of this code is in the log, if there is one).

import { appendFileSync, readFileSync } from "node:fs";
import { isMainThread } from "node:worker_threads";
import gw from "../../../../src/index.js";

const log = (line) => appendFileSync(process.env.APP_LOG, `${line}\n`);
const lines = () => readFileSync(process.env.APP_LOG, "utf8").split("\n").filter((line) => line !== "").length;

log(`start ${isMainThread ? "main" : "worker"}`);
try {
    const options = { "threads": 3, ...(process.env.APP_WORKER_URL ? { "workerUrl": process.env.APP_WORKER_URL } : {}) };
    const id = await gw.backend.addResource({ "backend": process.env.APP_BACKEND, options });
    log(`added ${gw.backend.listResources().find((resource) => resource.id === id).threads}`);
    for (let waited = 0; waited < 10000 && lines() < Number(process.env.APP_LINES); waited += 50) {
        await new Promise((resolve) => setTimeout(resolve, 50));
    }
    // A moment more, in which code that ran again without end would show.
    await new Promise((resolve) => setTimeout(resolve, 500));
    await gw.backend.removeResource(id);
} catch (error) {
    log(`refused ${error.message}`);
}
