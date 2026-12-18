// The GPU cases of cases/webgpu/fallback.js, ops that only the host has a kernel for, around work on the GPU, run on
// "vulkan" in Node (see vulkan-node.js); those about "webgpu" itself skip, with the reason.

import { cases } from "../cases/webgpu/fallback.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
