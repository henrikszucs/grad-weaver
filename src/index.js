// Public entry point. The API is declared in index.d.ts.
// Parts that are declared but not implemented yet throw an error that says so: saving and
// loading, the compiler plan, backends other than "js", and remote resources.

import * as activations from "./activations/index.js";
import { addResource, Channel, createChannel, isAvailable, listResources, offerResources, removeResource } from "./backend/registry.js";
import { listDTypes } from "./core/dtype.js";
import { BATCH } from "./core/graph/batch.js";
import { memory } from "./core/memory.js";
import { Tensor } from "./core/tensor.js";
import { Dataset } from "./data/dataset.js";
import { Codebook, DType, Float, Integer } from "./dtypes/index.js";
import { GradWeaverError, OutOfMemoryError, ResourceLostError } from "./errors.js";
import { HeNormal, Initializer, Zeros } from "./initializers/index.js";
import { Dense, Flatten, Input, Layer } from "./layers/index.js";
import { Loss, MeanSquaredError } from "./losses/index.js";
import { Metric, PSNR } from "./metrics/index.js";
import { create, load, Model } from "./model/index.js";
import { Adam, Optimizer } from "./optimizers/index.js";
import { VERSION } from "./version.js";

const gw = {
    "version": VERSION,
    memory,
    "backend": { addResource, removeResource, isAvailable, listResources, Channel, createChannel, offerResources },
    "data": { Tensor, Dataset },
    "dtypes": { DType, Integer, Float, Codebook, "list": listDTypes },
    "ops": { BATCH },
    "activations": { "define": activations.define },
    "initializers": { Initializer, Zeros, HeNormal },
    "layers": { Layer, Input, Flatten, Dense },
    "losses": { Loss, MeanSquaredError },
    "metrics": { Metric, PSNR },
    "optimizers": { Optimizer, Adam },
    "model": { Model, create, load },
    "errors": { GradWeaverError, OutOfMemoryError, ResourceLostError }
};

export default gw;
