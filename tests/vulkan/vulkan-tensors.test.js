// The Vulkan cases of cases/vulkan/tensors.js, in Node (see vulkan-node.js).

import { cases } from "../cases/vulkan/tensors.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
