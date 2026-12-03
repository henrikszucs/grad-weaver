// The GPU cases of webgpu-cases/edge-cases.js, in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/edge-cases.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
