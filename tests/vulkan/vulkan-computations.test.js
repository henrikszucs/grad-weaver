// The GPU cases of cases/webgpu/computations.js, gw.ops.Computation on a GPU, run on "vulkan" in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/computations.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
