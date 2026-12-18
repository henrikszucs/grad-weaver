// The Vulkan cases of cases/vulkan/shapes-products.js, products and convolutions at shapes drawn from a seed and
// at each kernel's variants (step 3 of the hardening plan), in Node (see vulkan-node.js).

import { cases } from "../cases/vulkan/shapes-products.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases);
