// The desktop backends' stand-ins (src/backend/desktop-stand-ins.js), which the browser build
// bundles in place of src/backend/desktop.js: the real modules' names and interface version, never
// available, and a refusal that says which build has the backend. The browser bundle itself, and
// the registry's refusal there, are tested in tests/package/dist.test.js.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as standIns from "../../../src/backend/desktop-stand-ins.js";
import * as desktop from "../../../src/backend/desktop.js";
import { INTERFACE_VERSION } from "../../../src/backend/interface.js";

// The backend modules a module exports, by the name it exports them under.
const backendsOf = (module) => Object.entries(module).filter(([, value]) => typeof value === "object" && typeof value.name === "string");

test("the stand-ins have the desktop backends' names and interface version", () => {
    const real = backendsOf(desktop);
    assert.deepEqual(real.map(([name]) => name), ["cuda", "vulkan"]);
    assert.deepEqual(backendsOf(standIns).map(([name]) => name), real.map(([name]) => name));
    for (const [name, backend] of real) {
        assert.equal(standIns[name].name, backend.name, name);
        assert.equal(standIns[name].interfaceVersion, backend.interfaceVersion, name);
        assert.equal(standIns[name].interfaceVersion, INTERFACE_VERSION, name);
        assert.equal(standIns[name].runsKernels, backend.runsKernels, `${name}: plugins' kernels for it register in both builds`);
        assert.equal(backend.absent, undefined, `${name}: the real backend is not a stand-in`);
    }
});

test("a stand-in is never available, lists no devices, and makes none", async () => {
    for (const [name, backend] of backendsOf(standIns)) {
        assert.equal(await backend.isAvailable(), false, name);
        assert.equal(await backend.isAvailable({ "auto": true }), false, name);
        assert.deepEqual(backend.listDevices(), [], name);
        await assert.rejects(backend.createDevice({ "resource": "r" }), (error) => {
            assert.equal(error.message, `Backend "${name}" ${standIns.ABSENT}.`);
            return true;
        });
    }
});

test("the refusal names the build that has the backend", () => {
    assert.match(standIns.ABSENT, /browser build/);
    assert.match(standIns.ABSENT, /dist\/gradweaver\.browser\.mjs/);
    assert.match(standIns.ABSENT, /full build, dist\/gradweaver\.mjs, has it/);
});
