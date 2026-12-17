// The cases of cases/vulkan/fused-reductions.js on "cuda": reductions that work out the element-wise
// work before them as they load, whose kernels are "vulkan"'s written as PTX, in Node (see cuda-node.js).

import { cases } from "../cases/vulkan/fused-reductions.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
