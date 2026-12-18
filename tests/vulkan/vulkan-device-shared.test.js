// The GPU cases of cases/webgpu/device.js, what runs where and how the device behaves, run on
// "vulkan" in Node (see vulkan-node.js); those about "webgpu" itself skip, with the reason.

import { cases } from "../cases/webgpu/device.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
