// The Vulkan cases of cases/vulkan/gathering.js, in Node (see vulkan-node.js): the work of submits
// that wait for nothing, gathered and sent in one vkQueueSubmit.

import { cases } from "../cases/vulkan/gathering.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
