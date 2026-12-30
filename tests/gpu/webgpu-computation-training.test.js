// The GPU cases of cases/webgpu/computation-training.js, a training loop over a model in a Computation (ops.update()) on a GPU, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/computation-training.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
