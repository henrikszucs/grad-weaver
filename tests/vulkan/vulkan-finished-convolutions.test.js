// The GPU cases of cases/webgpu/finished-convolutions.js, convolutions finished by the work after them, run on "vulkan" in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/finished-convolutions.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
