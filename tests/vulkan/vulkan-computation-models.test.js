// The GPU cases of cases/webgpu/computation-models.js, a model in a Computation (ops.predict()) on a GPU, run on "vulkan" in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/computation-models.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
