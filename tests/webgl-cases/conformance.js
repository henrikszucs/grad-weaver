// WebGL cases: the conformance sweep (../conformance/gpu.js) on the configuration's backend, an op
// a case: every op of the registry, for every dtype it takes, compared with the interpreter.

import { conformanceCases } from "../conformance/gpu.js";

export const cases = conformanceCases((devices) => ({ "device": devices.device, "backend": devices.backend }));
