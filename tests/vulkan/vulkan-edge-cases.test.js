// The GPU cases of cases/webgpu/edge-cases.js, fixed bugs of the device and its steps, run on
// "vulkan" in Node (see vulkan-node.js); those about "webgpu" itself skip, with the reason.

import { cases } from "../cases/webgpu/edge-cases.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
