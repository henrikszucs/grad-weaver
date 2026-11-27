// Public entry point. The API is declared in index.d.ts; namespaces are added here as they
// are implemented. So far: tensors, dtypes, memory reporting, errors and the batch marker.

import { listDTypes } from "./core/dtype.js";
import { BATCH } from "./core/graph/batch.js";
import { memory } from "./core/memory.js";
import { Tensor } from "./core/tensor.js";
import { Codebook, DType, Float, Integer } from "./dtypes/index.js";
import { GradWeaverError, OutOfMemoryError, ResourceLostError } from "./errors.js";
import { VERSION } from "./version.js";

const gw = {
    "version": VERSION,
    memory,
    "data": { Tensor },
    "ops": { BATCH },
    "dtypes": { DType, Integer, Float, Codebook, "list": listDTypes },
    "errors": { GradWeaverError, OutOfMemoryError, ResourceLostError }
};

export default gw;
