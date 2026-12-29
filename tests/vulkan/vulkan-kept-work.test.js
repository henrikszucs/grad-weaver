// The GPU cases of cases/webgpu/kept-work.js, the work on weights kept between a step's runs, run on "vulkan" in Node (see vulkan-node.js).

import { cases } from "../cases/webgpu/kept-work.js";
import { runCases } from "./vulkan-node.js";

await runCases(cases, { "shared": true });
