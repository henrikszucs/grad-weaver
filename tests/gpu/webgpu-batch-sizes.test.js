// The GPU cases of cases/webgpu/batch-sizes.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/batch-sizes.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
