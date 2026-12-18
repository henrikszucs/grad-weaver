// The GPU cases of cases/webgpu/step-edge-cases.js, fixed bugs of steps: placement, small work, views of variables, run on
// "cuda" in Node (see cuda-node.js); those about "webgpu" itself skip, with the reason.

import { cases } from "../cases/webgpu/step-edge-cases.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
