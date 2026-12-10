// The conformance sweep on the CPU backend (step 1 of docs/plans/done/2026-12-08-solid-backends.md):
// every op of the registry, in its cases (tests/cases/conformance/), for every dtype it takes, compiled
// as the interpreter computes it, bit for bit: with the compiler's passes, without fusion and
// rewrites, and on three threads that share every job however small (step 3); and each
// differentiable op's gradient, against central differences in float64 and compiled as
// interpreted. Under `npm run test:wasm` the CPU backend is "wasm", compared with the "js"
// reference kernels that the interpreter runs.

import assert from "node:assert/strict";
import { test } from "node:test";
import "../../src/index.js";
import { splitEveryJob } from "../../src/backend/cpu/threads/run.js";
import { listOps } from "../../src/ops/registry.js";
import { casesOf, EXEMPT } from "../cases/conformance/cases.js";
import { buildGradient, checkGradient, GRADIENT_EXEMPT } from "../cases/conformance/gradients.js";
import { failureReport, sweepOp } from "../cases/conformance/sweep.js";
import { compareWithInterpreter, CPU } from "../helpers/helpers.js";

const device = await CPU.module.createDevice({ "resource": "conformance" });
// Three threads, an odd number, so that units do not split evenly; a case is far smaller than the
// work threads take (THREAD_WORK), so they are made to take every job.
const threaded = await CPU.module.createDevice({ "resource": "conformance-threads", "options": { "threads": 3 } });
splitEveryJob(threaded.pool);

// How each case is compiled: as a model's steps are, with the least the compiler does, and on
// several threads.
const VARIANTS = [
    { "label": "", device },
    { "label": ", unfused", device, "fusion": false, "rewrites": false },
    { "label": ", on 3 threads", "device": threaded }
];

// Compares a build of a case with the interpreter in each variant: the messages of what disagreed.
function againstInterpreter(built) {
    const failures = [];
    for (const { label, ...variant } of VARIANTS) {
        try {
            compareWithInterpreter(built.graph, built.step, built.feeds, { "backend": CPU.name, ...variant });
        } catch (error) {
            failures.push(`${built.label}${label}: ${error.message.split("\n")[0]}`);
        }
    }
    return failures;
}

test("every op of the registry has conformance cases, or a reason it has none", () => {
    for (const op of listOps()) {
        const cases = casesOf(op);
        assert.ok(cases === null || cases.length > 0, `op "${op.name}" has no conformance cases (tests/cases/conformance/)`);
    }
    for (const name of Object.keys(EXEMPT)) {
        assert.ok(listOps().some((op) => op.name === name), `the exempt op "${name}" is not an op`);
    }
});

for (const op of listOps()) {
    const cases = casesOf(op);
    if (cases === null || cases.length === 0) {
        continue;
    }
    test(`${op.name}: compiled as interpreted, for every dtype it takes`, async () => {
        const { failures, counts } = await sweepOp(op, againstInterpreter);
        for (const [name, ran] of counts) {
            assert.ok(ran > 0, `the case "${name}" of ${op.name} ran for no dtype: its op refused every one`);
        }
        if (failures.length > 0) {
            assert.fail(failureReport(failures));
        }
    });
}

for (const op of listOps()) {
    const cases = casesOf(op);
    if (cases === null || cases.length === 0 || Object.hasOwn(GRADIENT_EXEMPT, op.name)) {
        continue;
    }
    test(`${op.name}: its gradient, against differences and compiled as interpreted`, () => {
        const failures = [];
        let checked = 0;
        for (const spec of cases) {
            const built = buildGradient(op.name, spec);
            if (built === null) {
                continue;
            }
            checked++;
            failures.push(...checkGradient(op.name, spec, built));
            if (built.step.fetches.length > 0) {
                try {
                    compareWithInterpreter(built.graph, built.step, built.feeds, { "backend": CPU.name, device });
                } catch (error) {
                    failures.push(`the gradient of ${op.name} (${spec.name}), compiled: ${error.message.split("\n")[0]}`);
                }
            }
        }
        assert.ok(checked > 0, `no case of ${op.name} has an input to differentiate: give one, or list the op in GRADIENT_EXEMPT with the reason`);
        if (failures.length > 0) {
            assert.fail(`${failures.length} mismatch(es) in ${checked} case(s):\n${failures.slice(0, 12).join("\n")}`);
        }
    });
}
