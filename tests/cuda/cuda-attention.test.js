// The cases of cases/vulkan/attention.js on "cuda", which writes their cooperative matrices as the
// tensor cores' mma.sync, in Node (see cuda-node.js).

import { cases } from "../cases/vulkan/attention.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
