// The GPU cases of cases/webgpu/elementwise.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/elementwise.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
