// The GPU cases of webgpu-cases/precision.js in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/precision.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
