// The GPU cases of cases/webgpu/handed-steps.js, steps fed and read on the device (eager ops'
// and Computations'), in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/handed-steps.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
