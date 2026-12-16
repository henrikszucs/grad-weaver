// What of the "cuda" backend needs no GPU: the profile's functions against the oldest driver the
// backend takes, the versions it takes and refuses and the PTX ISA of each, the names of CUDA's
// results, and the probe's PTX. The GPU cases are in tests/cuda/.

import assert from "node:assert/strict";
import { test } from "node:test";
import { CUDA_13, signaturesOf } from "../../../src/backend/cuda/driver/functions.js";
import { CudaError, LOST, resultName } from "../../../src/backend/cuda/driver/results.js";
import { FLOOR, isaOf, profileFor, versionText } from "../../../src/backend/cuda/driver/versions.js";
import { PROBE_PTX } from "../../../src/backend/cuda/probe.js";
import { CHECKS } from "../../../src/backend/gpu/probe.js";

test("every function of the CUDA 13 profile is in every driver the backend takes, from CUDA 12.0 on", () => {
    for (const [name, { symbol, since }] of Object.entries(CUDA_13)) {
        assert.ok(since <= FLOOR, `${name} (${symbol}) came with CUDA ${versionText(since)}`);
    }
    const signatures = signaturesOf(CUDA_13);
    assert.equal(Object.keys(signatures).length, Object.keys(CUDA_13).length, "a symbol a function");
    assert.deepEqual(signatures.cuMemAlloc_v2, { "arguments": ["pointer", "uint64"], "return": "int32" });
    assert.deepEqual(signatures.cuLaunchKernel.arguments.length, 11);
});

test("a driver of CUDA 13 takes the CUDA 13 profile; one of CUDA 12, or older, is refused by name", () => {
    assert.equal(profileFor(13050).profile, CUDA_13);
    assert.equal(profileFor(14020).profile, CUDA_13, "a newer driver takes the newest profile");
    assert.match(profileFor(12090).missing, /^CUDA 12 drivers are not supported yet \(this one is of CUDA 12\.9\): update the driver to R580 or later/);
    assert.match(profileFor(11080).missing, /driver is of CUDA 11\.8, and the backend needs CUDA 13/);
    assert.equal(versionText(13050), "13.5");
});

test("the newest PTX ISA a driver compiles: its release's, or an older one's where the table has none", () => {
    assert.equal(isaOf(12000), "8.0");
    assert.equal(isaOf(12050), "8.4", "between two releases, the older one's");
    assert.equal(isaOf(12090), "8.8");
    assert.equal(isaOf(13000), "9.0");
    assert.equal(isaOf(13050), "9.5", "this machine's driver: 9.5, which it compiles, and not 9.6");
    assert.equal(isaOf(14000), "9.5", "a driver newer than the table, the table's newest");
    assert.equal(isaOf(11080), null);
});

test("CUDA's results have their names; those that leave the context unusable lose the device", () => {
    assert.equal(resultName(702), "CUDA_ERROR_LAUNCH_TIMEOUT");
    assert.equal(resultName(12345), "CUresult 12345");
    assert.ok(LOST.has(700) && LOST.has(702) && LOST.has(719) && !LOST.has(2));
    const error = new CudaError("cuModuleLoadDataEx", 218, "ptxas fatal");
    assert.equal(error.name, "CudaError");
    assert.equal(error.message, "CUDA: cuModuleLoadDataEx failed with CUDA_ERROR_INVALID_PTX: ptxas fatal.");
});

test("the probe's PTX is of ISA 7.0 for Maxwell, and calculates each check of its segment in IEEE's arithmetic", () => {
    assert.match(PROBE_PTX, /^\.version 7\.0\n\.target sm_52\n\.address_size 64\n/);
    for (const [k, { op }] of CHECKS.entries()) {
        const instruction = { "mul": "mul.rn.f32 %fr, %fa, %fb", "add": "add.rn.f32 %fr, %fa, %fb", "div": "div.rn.f32 %fr, %fa, %fb", "sub": "sub.rn.f32 %fr, %fa, %fb", "index": "add.rn.f32 %fr, %fa, %fi" }[op];
        assert.ok(PROBE_PTX.includes(`setp.eq.u32 %p, %segment, ${k};\n    @%p ${instruction};`), `check ${k}: ${op}`);
    }
    assert.doesNotMatch(PROBE_PTX, /\.ftz|\.approx/, "no flushing of subnormal numbers, no approximations");
});
