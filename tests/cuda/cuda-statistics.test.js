// The cases of cases/webgpu/statistics.js on "cuda": a value's mean and variance in one kernel,
// "vulkan"'s written as PTX, in Node (see cuda-node.js).

import { cases } from "../cases/webgpu/statistics.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
