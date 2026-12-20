// The CUDA cases of cases/cuda/lost.js, in Node (see cuda-node.js): a kernel's fault, which CUDA
// keeps for the rest of the process, so in a test file, and a process, of its own.

import { cases } from "../cases/cuda/lost.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
