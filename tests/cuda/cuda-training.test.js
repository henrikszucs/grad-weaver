// The GPU cases of cases/webgpu/training.js, models that train on the GPU as on the CPU, run on
// "cuda" in Node (see cuda-node.js).

import { cases } from "../cases/webgpu/training.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
