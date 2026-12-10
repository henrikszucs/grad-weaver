// The GPU cases of cases/webgpu/kernels.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/kernels.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
