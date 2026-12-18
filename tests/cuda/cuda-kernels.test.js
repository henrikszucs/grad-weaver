// The GPU cases of cases/webgpu/kernels.js, the kernels that are not element-wise, run on
// "cuda" in Node (see cuda-node.js); those about "webgpu" itself skip, with the reason.

import { cases } from "../cases/webgpu/kernels.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
