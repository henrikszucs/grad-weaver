// The GPU cases of cases/webgpu/handed-steps.js, steps fed and read on the device (eager ops'
// and Computations'), run on "vulkan" in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/handed-steps.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
