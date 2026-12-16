// The CUDA cases of cases/cuda/launches.js, in Node (see cuda-node.js).

import { cases } from "../cases/cuda/launches.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
