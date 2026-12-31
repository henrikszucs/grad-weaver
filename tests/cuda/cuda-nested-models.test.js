// The GPU cases of cases/webgpu/nested-models.js, a model inside another (gw.layers.Nested) on a GPU, run on "cuda" in Node (see cuda-node.js).

import { cases } from "../cases/webgpu/nested-models.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
