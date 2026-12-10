// A worker that answers a pool as another version of the library would, for
// tests/unit/backends/threads-workers.test.js.

import { parentPort } from "node:worker_threads";

parentPort.once("message", () => parentPort.postMessage({ "ready": "0.0.0-other" }));
