// The GPU cases of webgpu-cases/tensor-datasets.js, in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/tensor-datasets.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
