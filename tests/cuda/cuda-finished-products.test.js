// The GPU cases of cases/webgpu/finished-products.js, products of float32 finished by the work after them, run on "cuda" in Node (see cuda-node.js).

import { cases } from "../cases/webgpu/finished-products.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
