// The cases of cases/vulkan/matrices.js on "cuda", which writes their cooperative matrices as the
// tensor cores' mma.sync (src/backend/cuda/ptx/matrices.js), in Node (see cuda-node.js).

import { cases } from "../cases/vulkan/matrices.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
