// The GPU cases of cases/webgpu/precision.js, dtypes as kernels declare them, and compile.precision, run on
// "cuda" in Node (see cuda-node.js); those about "webgpu" itself skip, with the reason.

import { cases } from "../cases/webgpu/precision.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
