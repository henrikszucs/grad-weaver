// A worker of a pool that knows a kind of job that ends its thread in the middle of a chunk, for
// tests/unit/backends/threads-workers.test.js: the library's worker (which pool.js holds), and the
// kind "test.endsInside", whose chunk marks that it began (in its job's shared `began`) and ends the
// thread before it is done, as an engine that ends a worker would.

import { defineJob } from "../../../../src/backend/cpu/threads/jobs.js";
import "../../../../src/backend/cpu/threads/pool.js";

defineJob("test.endsInside", {
    "units": (job) => job.units,
    "work": () => Infinity,
    "run": (job) => {
        Atomics.store(job.began, 0, 1);
        process.exit(9);
    }
});
