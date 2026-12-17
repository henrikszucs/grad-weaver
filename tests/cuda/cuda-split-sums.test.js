// The cases of cases/vulkan/split-sums.js on "cuda", which writes their SPIR-V as PTX, in Node (see
// cuda-node.js).

import { cases } from "../cases/vulkan/split-sums.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
