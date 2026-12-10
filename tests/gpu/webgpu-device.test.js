// The GPU cases of cases/webgpu/device.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/device.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
