// The GPU cases of webgpu-cases/tensors.js, in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/tensors.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
