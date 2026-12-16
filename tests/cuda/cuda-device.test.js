// The CUDA cases of cases/cuda/device.js, in Node (see cuda-node.js).

import { cases } from "../cases/cuda/device.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
