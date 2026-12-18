// The GPU cases of cases/webgpu/math-edge-cases.js, fixed bugs of the math ops at the limits of float32, run on
// "cuda" in Node (see cuda-node.js); those about "webgpu" itself skip, with the reason.

import { cases } from "../cases/webgpu/math-edge-cases.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
