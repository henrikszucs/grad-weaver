// The conformance sweep on the CPU backend (step 1 of docs/plans/2026-12-08-solid-backends.md):
// every op of the registry, in its cases (tests/conformance/), for every dtype it takes, compiled
// as the interpreter computes it, bit for bit: with the compiler's passes and without fusion and
// rewrites; and each differentiable op's gradient, against central differences in float64 and
// compiled as interpreted. Under `npm run test:wasm` the CPU backend is "wasm".

import assert from "node:assert/strict";
import { test } from "node:test";
import "../src/index.js";
import { listOps } from "../src/ops/registry.js";
import { buildCase, dtypePairs } from "./conformance/build.js";
import { casesOf, EXEMPT } from "./conformance/cases.js";
import { buildGradient, checkGradient, GRADIENT_EXEMPT } from "./conformance/gradients.js";
import { DTYPES } from "./conformance/values.js";
import { compareWithInterpreter, CPU } from "./helpers.js";

const device = await CPU.module.createDevice({ "resource": "conformance" });

// How each case is compiled: as a model's steps are, and with the least the compiler does.
const VARIANTS = [{}, { "fusion": false, "rewrites": false }];

// Runs every case of an op for every pair of dtypes it takes; returns the failures as messages
// and the number of builds that ran per case.
function sweep(op) {
    const failures = [];
    const counts = [];
    for (const spec of casesOf(op)) {
        let ran = 0;
        for (const [x, y] of dtypePairs(spec, DTYPES)) {
            const built = buildCase(op.name, spec, x, y);
            if (built === null) {
                continue;
            }
            ran++;
            for (const variant of VARIANTS) {
                try {
                    compareWithInterpreter(built.graph, built.step, built.feeds, { "backend": CPU.name, device, ...variant });
                } catch (error) {
                    failures.push(`${built.label}${variant.fusion === false ? ", unfused" : ""}: ${error.message.split("\n")[0]}`);
                }
            }
        }
        counts.push([spec.name, ran]);
    }
    return { failures, counts };
}

test("every op of the registry has conformance cases, or a reason it has none", () => {
    for (const op of listOps()) {
        const cases = casesOf(op);
        assert.ok(cases === null || cases.length > 0, `op "${op.name}" has no conformance cases (tests/conformance/)`);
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
    test(`${op.name}: compiled as interpreted, for every dtype it takes`, () => {
        const { failures, counts } = sweep(op);
        for (const [name, ran] of counts) {
            assert.ok(ran > 0, `the case "${name}" of ${op.name} ran for no dtype: its op refused every one`);
        }
        if (failures.length > 0) {
            assert.fail(`${failures.length} mismatch(es):\n${failures.slice(0, 12).join("\n")}`);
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
