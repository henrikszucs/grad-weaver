// The GPU cases of cases/webgpu/probe.js in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/probe.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
