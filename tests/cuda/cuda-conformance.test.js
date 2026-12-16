// The CUDA cases of cases/cuda/conformance.js, in Node (see cuda-node.js).

import { cases } from "../cases/cuda/conformance.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
