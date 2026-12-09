// The GPU cases of webgpu-cases/batch-sizes.js, in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/batch-sizes.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
