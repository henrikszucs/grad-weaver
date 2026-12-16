// The CUDA cases of cases/cuda/tensors.js, in Node (see cuda-node.js).

import { cases } from "../cases/cuda/tensors.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
