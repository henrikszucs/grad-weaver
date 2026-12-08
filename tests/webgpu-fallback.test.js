// The GPU cases of webgpu-cases/fallback.js in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/fallback.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
