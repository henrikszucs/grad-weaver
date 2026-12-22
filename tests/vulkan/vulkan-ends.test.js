// The Vulkan cases of cases/vulkan/ends.js, in Node (see vulkan-node.js): reads resolved once the
// GPU has written their submit's number into a word of host memory.

import { cases } from "../cases/vulkan/ends.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
