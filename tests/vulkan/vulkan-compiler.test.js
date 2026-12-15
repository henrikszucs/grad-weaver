// The Vulkan cases of cases/vulkan/compiler.js, in Node (see vulkan-node.js).

import { cases } from "../cases/vulkan/compiler.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
