// The GPU cases of webgpu-cases/elementwise.js, in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/elementwise.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
