// The Vulkan cases of cases/vulkan/products.js, in Node (see vulkan-node.js).

import { cases } from "../cases/vulkan/products.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
