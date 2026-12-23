// The GPU cases of cases/webgpu/products.js, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/products.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
