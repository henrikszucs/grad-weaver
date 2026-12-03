// WebGL cases: tensors on a resource, the cases of webgpu-cases/tensors.js on each configuration
// of the WebGL backends: values move to the GPU and back in every dtype it holds, predict() on
// inputs there gives its outputs there, and what a removed resource leaves.

import { tensorCases } from "../webgpu-cases/tensors.js";

export const cases = tensorCases.map(({ name, run }) => ({ name, "run": ({ backend, options }) => run({ backend, options }) }));
