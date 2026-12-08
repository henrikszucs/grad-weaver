// The GPU cases of webgpu-cases/conformance.js, the conformance sweep, in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/conformance.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
