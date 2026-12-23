// The GPU cases of cases/webgpu/statistics.js on "vulkan", in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/statistics.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
