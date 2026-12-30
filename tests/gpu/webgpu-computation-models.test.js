// The GPU cases of cases/webgpu/computation-models.js, a model in a Computation (ops.predict()) on a GPU, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/computation-models.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
