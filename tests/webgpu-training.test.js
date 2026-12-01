// The GPU cases of webgpu-cases/training.js, in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/training.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
