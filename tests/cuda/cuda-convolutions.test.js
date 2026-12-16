// The cases of cases/vulkan/convolutions.js on "cuda", which writes their cooperative matrices as
// the tensor cores' mma.sync, in Node (see cuda-node.js).

import { cases } from "../cases/vulkan/convolutions.js";
import { runCases } from "./cuda-node.js";

await runCases(cases);
