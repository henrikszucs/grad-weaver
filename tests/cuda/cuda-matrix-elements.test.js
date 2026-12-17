// The cases of cases/vulkan/matrix-elements.js on "cuda", which writes their SPIR-V as PTX, in Node
// (see cuda-node.js).

import { cases } from "../cases/vulkan/matrix-elements.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
