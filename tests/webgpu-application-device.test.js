// The GPU cases of webgpu-cases/application-device.js, in Node (see webgpu-node.js).

import { cases } from "./webgpu-cases/application-device.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
