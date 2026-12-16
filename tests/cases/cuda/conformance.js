// CUDA cases: the conformance sweep (../conformance/gpu.js) of every op on the "cuda" backend, for
// every dtype it takes, compared with the interpreter as agreement.js says: the kernels of the
// "vulkan" backend, their SPIR-V written as PTX (src/backend/cuda/ptx/). Run in Node by
// tests/cuda/cuda-conformance.test.js.

import { getResource } from "../../../src/backend/resources.js";
import { conformanceCases } from "../conformance/gpu.js";
import { caseList } from "../webgpu/checks.js";
import { onResource } from "../webgpu/tensors.js";

export const { cases, add } = caseList();

for (const { name, run } of conformanceCases((device) => ({ device, "backend": "cuda" }))) {
    add(name, () => onResource({ "backend": "cuda", "options": {} }, (resource) => run(getResource(resource).device)));
}
