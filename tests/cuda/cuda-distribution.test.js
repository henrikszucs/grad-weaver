// The GPU cases of cases/webgpu/distribution.js, models on several resources, the GPU among them, run on
// "cuda" in Node (see cuda-node.js); those about "webgpu" itself skip, with the reason.

import { cases } from "../cases/webgpu/distribution.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
