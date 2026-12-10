// The GPU cases of cases/webgpu/training.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/training.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
