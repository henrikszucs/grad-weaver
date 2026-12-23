// The GPU cases of cases/webgpu/products.js on "vulkan", in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/products.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
