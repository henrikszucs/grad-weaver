// The GPU cases of cases/webgpu/nested-models.js, a model inside another (gw.layers.Nested) on a GPU, run in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/nested-models.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
