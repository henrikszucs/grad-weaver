// The GPU cases of cases/webgpu/edge-cases.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/edge-cases.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
