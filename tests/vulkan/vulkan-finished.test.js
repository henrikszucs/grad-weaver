// The Vulkan cases of cases/vulkan/finished.js, in Node (see vulkan-node.js).

import { cases } from "../cases/vulkan/finished.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
