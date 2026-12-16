// The cases of cases/vulkan/compiler.js on "cuda", which writes their SPIR-V as PTX, in Node (see
// cuda-node.js).

import { cases } from "../cases/vulkan/compiler.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
