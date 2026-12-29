// The GPU cases of cases/webgpu/kept-work.js, the work on weights kept between a step's runs, in Node (see webgpu-node.js).

import { cases } from "../cases/webgpu/kept-work.js";
import { runCases } from "./webgpu-node.js";

await runCases(cases);
