// The GPU cases of cases/webgpu/fallback.js in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/fallback.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
