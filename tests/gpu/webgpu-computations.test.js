// The GPU cases of cases/webgpu/computations.js, gw.ops.Computation on a GPU, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/computations.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
