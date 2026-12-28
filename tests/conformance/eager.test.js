// The conformance sweep run eagerly on the CPU backend (step 4 of docs/plans/done/2026-12-28-eager-ops.md):
// every case of every op (tests/cases/conformance/), for every dtype it takes, called as an eager op
// (gw.ops.eager) on tensors, gives the interpreter's results bit for bit. Under `npm run test:wasm`
// the CPU backend is "wasm".

import assert from "node:assert/strict";
import { test } from "node:test";
import gw from "../../src/index.js";
import { listOps } from "../../src/ops/registry.js";
import { casesOf } from "../cases/conformance/cases.js";
import { eagerCall, EAGER_EXEMPT } from "../cases/conformance/eager.js";
import { failureReport, sweepOp } from "../cases/conformance/sweep.js";
import { assertSameValues } from "../helpers/helpers.js";

// Compares the eager call of a build with the interpreter: the messages of what disagreed.
async function againstInterpreter(op, built, ran) {
    const call = eagerCall(op, built);
    if (call === null) {
        return [];
    }
    ran.count++;
    try {
        const { expected, actual } = await call.run((tensor) => tensor);
        try {
            actual.forEach((tensor, k) => {
                assert.deepEqual(tensor.shape, expected[k].shape, `the shape of result ${k}`);
                assert.equal(tensor.dtype, expected[k].dtype, `the dtype of result ${k}`);
            });
            for (const [k, tensor] of actual.entries()) {
                assertSameValues(await tensor.data(), await expected[k].data(), `result ${k}`);
            }
        } finally {
            [...expected, ...actual].forEach((tensor) => tensor.dispose());
        }
    } catch (error) {
        return [`${built.label}, eagerly: ${error.message.split("\n")[0]}`];
    }
    return [];
}

for (const op of listOps()) {
    const cases = casesOf(op);
    if (cases === null || cases.length === 0 || Object.hasOwn(EAGER_EXEMPT, op.name)) {
        continue;
    }
    test(`${op.name}: called eagerly as interpreted, for every dtype it takes`, async () => {
        const ran = { "count": 0 };
        const { failures } = await sweepOp(op, (built) => againstInterpreter(op, built, ran));
        assert.ok(ran.count > 0, `no case of ${op.name} could be called eagerly: name it in EAGER_EXEMPT with the reason`);
        if (failures.length > 0) {
            assert.fail(failureReport(failures));
        }
        gw.ops.eager.clear();
    });
}

test("every op exempt from the eager sweep is an op", () => {
    for (const name of Object.keys(EAGER_EXEMPT)) {
        assert.ok(listOps().some((op) => op.name === name), `the exempt op "${name}" is not an op`);
    }
});
