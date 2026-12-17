// The Vulkan cases of cases/vulkan/fused-reductions.js, in Node (see vulkan-node.js).

import { cases } from "../cases/vulkan/fused-reductions.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
