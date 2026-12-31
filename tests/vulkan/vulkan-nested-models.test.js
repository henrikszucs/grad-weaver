// The GPU cases of cases/webgpu/nested-models.js, a model inside another (gw.layers.Nested) on a GPU, run on "vulkan" in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/nested-models.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
