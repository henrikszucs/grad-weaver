// The GPU cases of cases/webgpu/kept-work.js, the work on weights kept between a step's runs, run on "cuda" in Node (see cuda-node.js).

import { cases } from "../cases/webgpu/kept-work.js";
import { runCases } from "./cuda-node.js";

await runCases(cases, { "shared": true });
