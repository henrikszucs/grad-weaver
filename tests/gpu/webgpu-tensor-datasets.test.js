// The GPU cases of cases/webgpu/tensor-datasets.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/tensor-datasets.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
