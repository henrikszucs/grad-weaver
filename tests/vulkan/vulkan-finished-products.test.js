// The GPU cases of cases/webgpu/finished-products.js, products of float32 finished by the work after them, run on "vulkan" in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/finished-products.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
