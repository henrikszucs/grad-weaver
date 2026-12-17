// The cases of cases/vulkan/finished.js on "cuda": products finished by the element-wise work after
// them, whose kernels are "vulkan"'s, written as PTX (src/backend/cuda/ptx/), in Node (see cuda-node.js).

import { cases } from "../cases/vulkan/finished.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
