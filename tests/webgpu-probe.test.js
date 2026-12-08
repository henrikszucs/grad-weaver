// The GPU cases of webgpu-cases/probe.js in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/probe.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
