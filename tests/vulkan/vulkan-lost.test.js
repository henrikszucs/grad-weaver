// The Vulkan cases of cases/vulkan/lost.js, in Node (see vulkan-node.js): devices that Vulkan
// reports lost, through the process's Vulkan wrapped, so in a test file, and a process, of its own.

import { cases } from "../cases/vulkan/lost.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
