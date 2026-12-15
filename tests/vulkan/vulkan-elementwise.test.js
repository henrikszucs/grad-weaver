// The Vulkan cases of cases/vulkan/elementwise.js, in Node (see vulkan-node.js).

import { cases } from "../cases/vulkan/elementwise.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
