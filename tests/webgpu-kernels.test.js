// The GPU cases of webgpu-cases/kernels.js, in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/kernels.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
