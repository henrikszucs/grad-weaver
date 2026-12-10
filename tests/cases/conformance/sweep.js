// Runs the conformance cases of an op on a backend: the CPU's test (tests/conformance/conformance.test.js) and
// the GPU cases (gpu.js) alike. Free of Node.

import { buildCase, dtypePairs } from "./build.js";
import { casesOf } from "./cases.js";
import { DTYPES } from "./values.js";

// The builds of every case of `op`, one by one, for the dtypes `pairsOf(spec)` gives; each case's
// [name, builds] goes to `counts` as it is built.
function* buildsOf(op, pairsOf, counts) {
    for (const spec of casesOf(op) ?? []) {
        const count = [spec.name, 0];
        counts.push(count);
        for (const [x, y] of pairsOf(spec)) {
            const built = buildCase(op.name, spec, x, y);
            if (built !== null) {
                count[1]++;
                yield built;
            }
        }
    }
}

/**
 * Builds every case of `op` (its definition from the registry) for the dtypes `pairsOf(spec)`
 * gives ([x, y] pairs; by default every one the case sweeps) and checks each build with
 * `check(built)`, which returns, or resolves to, the messages of what disagreed; `concurrency`
 * builds at a time (a GPU's reads overlap, where each waits for the device: Firefox answers them
 * every 100 ms). Resolves to { failures, counts }: the messages, in the order of the builds, and
 * [case name, builds that ran] for each case, so that a case its op refused for every dtype shows.
 */
export async function sweepOp(op, check, { pairsOf = (spec) => dtypePairs(spec, DTYPES), concurrency = 1 } = {}) {
    const counts = [];
    const builds = buildsOf(op, pairsOf, counts);
    const results = [];
    const next = async () => {
        for (let step = builds.next(); !step.done; step = builds.next()) {
            const index = results.length;
            results.push([]);
            results[index] = await check(step.value);
        }
    };
    await Promise.all(Array.from({ "length": concurrency }, next));
    return { "failures": results.flat(), counts };
}

// The messages of a failed sweep: how many, and the first dozen.
export function failureReport(failures) {
    return `${failures.length} mismatch(es):\n${failures.slice(0, 12).join("\n")}`;
}
