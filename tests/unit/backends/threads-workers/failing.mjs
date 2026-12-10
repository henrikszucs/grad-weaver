// A worker of a pool that knows a kind of job that fails, for tests/unit/backends/threads-workers.test.js:
// the library's worker (which pool.js holds), and the kind "test.fails", whose every chunk throws.

import { defineJob } from "../../../../src/backend/cpu/threads/jobs.js";
import "../../../../src/backend/cpu/threads/pool.js";

defineJob("test.fails", {
    "units": (job) => job.units,
    "work": () => Infinity,
    "run": () => {
        throw new Error("this job fails");
    }
});
