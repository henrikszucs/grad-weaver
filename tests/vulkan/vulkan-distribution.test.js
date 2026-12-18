// The GPU cases of cases/webgpu/distribution.js, models on several resources, the GPU among them, run on
// "vulkan" in Node (see vulkan-node.js); those about "webgpu" itself skip, with the reason.

import { cases } from "../cases/webgpu/distribution.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
