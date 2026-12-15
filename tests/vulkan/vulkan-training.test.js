// The GPU cases of cases/webgpu/training.js, models that train on the GPU as on the CPU, run on
// "vulkan" in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/training.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
