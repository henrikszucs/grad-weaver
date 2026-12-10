// The GPU cases of cases/webgpu/tensors.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/tensors.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
