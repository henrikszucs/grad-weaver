// The GPU cases of cases/webgpu/math-edge-cases.js in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/math-edge-cases.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
