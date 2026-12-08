// Runs the conformance cases of an op on a backend: the CPU's test (tests/conformance.test.js) and
// the GPU cases (gpu.js) alike. Free of Node.

import { buildCase, dtypePairs } from "./build.js";
import { casesOf } from "./cases.js";
import { DTYPES } from "./values.js";

/**
 * Builds every case of `op` (its definition from the registry) for the dtypes `pairsOf(spec)`
 * gives ([x, y] pairs; by default every one the case sweeps) and checks each build with
 * `check(built)`, which returns, or resolves to, the messages of what disagreed. Resolves to
 * { failures, counts }: the messages, and [case name, builds that ran] for each case, so that a
 * case its op refused for every dtype shows.
 */
export async function sweepOp(op, check, { pairsOf = (spec) => dtypePairs(spec, DTYPES) } = {}) {
    const failures = [];
    const counts = [];
    for (const spec of casesOf(op) ?? []) {
        let ran = 0;
        for (const [x, y] of pairsOf(spec)) {
            const built = buildCase(op.name, spec, x, y);
            if (built === null) {
                continue;
            }
            ran++;
            failures.push(...await check(built));
        }
        counts.push([spec.name, ran]);
    }
    return { failures, counts };
}

// The messages of a failed sweep: how many, and the first dozen.
export function failureReport(failures) {
    return `${failures.length} mismatch(es):\n${failures.slice(0, 12).join("\n")}`;
}
