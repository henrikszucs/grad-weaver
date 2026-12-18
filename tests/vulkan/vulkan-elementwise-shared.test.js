// The GPU cases of cases/webgpu/elementwise.js, element-wise ops on the GPU as the interpreter computes them, run on
// "vulkan" in Node (see vulkan-node.js); those about "webgpu" itself skip, with the reason.

import { cases } from "../cases/webgpu/elementwise.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
