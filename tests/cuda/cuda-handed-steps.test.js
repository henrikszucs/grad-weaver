// The GPU cases of cases/webgpu/handed-steps.js, steps fed and read on the device (eager ops'
// and Computations'), run on "cuda" in Node (see cuda-node.js).

import { cases } from "../cases/webgpu/handed-steps.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
