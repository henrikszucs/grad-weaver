// The Vulkan cases of cases/vulkan/shapes-others.js, attention and the reductions at shapes drawn from a seed and
// at each kernel's variants (step 3 of the hardening plan), in Node (see vulkan-node.js).

import { cases } from "../cases/vulkan/shapes-others.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
