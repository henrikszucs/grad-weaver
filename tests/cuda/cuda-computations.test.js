// The GPU cases of cases/webgpu/computations.js, gw.ops.Computation on a GPU, run on "cuda" in Node (see cuda-node.js).

import { cases } from "../cases/webgpu/computations.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
