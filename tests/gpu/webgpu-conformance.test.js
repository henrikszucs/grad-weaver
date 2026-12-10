// The GPU cases of cases/webgpu/conformance.js, the conformance sweep, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/conformance.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
