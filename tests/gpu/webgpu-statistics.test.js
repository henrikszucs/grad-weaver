// The GPU cases of cases/webgpu/statistics.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/statistics.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
