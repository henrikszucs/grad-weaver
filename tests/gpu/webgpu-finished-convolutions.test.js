// The GPU cases of cases/webgpu/finished-convolutions.js, convolutions finished by the work after them, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/finished-convolutions.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
