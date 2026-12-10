// The GPU cases of cases/webgpu/distribution.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/distribution.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
