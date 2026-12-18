// The CUDA cases of cases/vulkan/shapes-others.js, attention and the reductions at shapes drawn from a seed and
// at each kernel's variants (step 3 of the hardening plan), in Node (see cuda-node.js).

import { cases } from "../cases/vulkan/shapes-others.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
