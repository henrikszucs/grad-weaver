// The Vulkan cases of cases/vulkan/conformance.js, in Node (see vulkan-node.js).

import { cases } from "../cases/vulkan/conformance.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
