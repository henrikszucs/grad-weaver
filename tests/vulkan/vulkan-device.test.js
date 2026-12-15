// The Vulkan cases of cases/vulkan/device.js, in Node (see vulkan-node.js).

import { cases } from "../cases/vulkan/device.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
