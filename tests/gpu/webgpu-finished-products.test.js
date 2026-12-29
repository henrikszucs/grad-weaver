// The GPU cases of cases/webgpu/finished-products.js, products of float32 finished by the work after them, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/finished-products.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
