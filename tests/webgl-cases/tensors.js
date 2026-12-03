// WebGL cases: tensors on a resource, the cases of webgpu-cases/tensors.js and tensor-datasets.js
// on each configuration of the WebGL backends: values move to the GPU and back in every dtype it
// holds, predict() on inputs there gives its outputs there, datasets of them are stacked there,
// and what a removed resource leaves.

import { datasetCases } from "../webgpu-cases/tensor-datasets.js";
import { tensorCases } from "../webgpu-cases/tensors.js";

export const cases = [...tensorCases, ...datasetCases].map(({ name, run }) => ({ name, "run": ({ backend, options }) => run({ backend, options }) }));
