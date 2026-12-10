// The GPU cases of cases/webgpu/precision.js in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/precision.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
