// The GPU cases of webgpu-cases/pixels.js, in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/pixels.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
