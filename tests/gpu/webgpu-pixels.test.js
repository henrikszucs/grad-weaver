// The GPU cases of cases/webgpu/pixels.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/pixels.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
