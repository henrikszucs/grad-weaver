// Public entry point. The API is declared in index.d.ts; namespaces are added here as they
// are implemented. So far: tensors, memory reporting, errors and the batch marker.

import { BATCH } from "./core/graph/batch.js";
import { memory } from "./core/memory.js";
import { Tensor } from "./core/tensor.js";
import { GradWeaverError, OutOfMemoryError, ResourceLostError } from "./errors.js";
import { VERSION } from "./version.js";

const gw = {
    "version": VERSION,
    memory,
    "data": { Tensor },
    "ops": { BATCH },
    "errors": { GradWeaverError, OutOfMemoryError, ResourceLostError }
};

export default gw;
