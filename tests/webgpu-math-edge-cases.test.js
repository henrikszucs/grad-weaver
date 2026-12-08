// The GPU cases of webgpu-cases/math-edge-cases.js in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/math-edge-cases.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
