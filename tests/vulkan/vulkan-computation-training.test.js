// The GPU cases of cases/webgpu/computation-training.js, a training loop over a model in a Computation (ops.update()) on a GPU, run on "vulkan" in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/computation-training.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
