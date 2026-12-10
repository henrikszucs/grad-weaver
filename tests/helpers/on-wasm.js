// Makes "wasm" the CPU backend of the tests. `npm run test:wasm` (tests/run.js --wasm) preloads
// this module, so that every test that runs on the default CPU backend runs on "wasm" instead: the
// models that name no resource, and the executables of tests that use CPU from helpers.js.

import { setDefaultBackend } from "../../src/backend/registry.js";

setDefaultBackend("wasm");
