// Public entry point. The API is declared in index.d.ts.
// Parts that are declared but not implemented yet throw an error that says so: saving and
// loading, compile options other than "kernels" and "fusion", several resources, and remote
// resources.
//
// The API is one object, `gw`, which is the default export. Every namespace is a named export
// too, as index.d.ts declares: `import gw from "gradweaver"` and
// `import { layers } from "gradweaver"` both work, and so does `require("gradweaver")`.

import * as activationRegistry from "./activations/index.js";
import { addResource, Channel, createChannel, isAvailable, listResources, offerResources, removeResource } from "./backend/registry.js";
import { listDTypes } from "./core/dtype.js";
import { BATCH } from "./core/graph/batch.js";
import { memory } from "./core/memory.js";
import { Tensor } from "./core/tensor.js";
import { Dataset } from "./data/dataset.js";
import { Codebook, DType, Float, Integer } from "./dtypes/index.js";
import { CompileError, GradWeaverError, OutOfMemoryError, ResourceLostError } from "./errors.js";
import { HeNormal, Initializer, Ones, RandomUniform, Zeros } from "./initializers/index.js";
import { AveragePooling2D, BatchNormalization, Concatenate, Conv2D, Dense, Dropout, Embedding, Flatten, GlobalAveragePooling2D, GlobalMaxPooling2D, Input, Layer, LayerNormalization, MaxPooling2D } from "./layers/index.js";
import { BinaryCrossEntropy, Loss, MeanSquaredError, SoftmaxCrossEntropy } from "./losses/index.js";
import { BinaryAccuracy, CategoricalAccuracy, MeanAbsoluteError, Metric, PSNR } from "./metrics/index.js";
import { create, load, Model } from "./model/index.js";
import { Adam, Optimizer } from "./optimizers/index.js";
import { VERSION } from "./version.js";

export const version = VERSION;
export { memory };
export const backend = { addResource, removeResource, isAvailable, listResources, Channel, createChannel, offerResources };
export const data = { Tensor, Dataset };
export const dtypes = { DType, Integer, Float, Codebook, "list": listDTypes };
export const ops = { BATCH };
export const activations = { "define": activationRegistry.define };
export const initializers = { Initializer, Zeros, Ones, HeNormal, RandomUniform };
export const layers = {
    Layer, Input, Flatten, Dense, Conv2D, MaxPooling2D, AveragePooling2D, GlobalAveragePooling2D, GlobalMaxPooling2D,
    Dropout, BatchNormalization, LayerNormalization, Embedding, Concatenate
};
export const losses = { Loss, MeanSquaredError, SoftmaxCrossEntropy, BinaryCrossEntropy };
export const metrics = { Metric, PSNR, CategoricalAccuracy, BinaryAccuracy, MeanAbsoluteError };
export const optimizers = { Optimizer, Adam };
export const model = { Model, create, load };
export const errors = { GradWeaverError, CompileError, OutOfMemoryError, ResourceLostError };

const gw = { version, memory, backend, data, dtypes, ops, activations, initializers, layers, losses, metrics, optimizers, model, errors };

export default gw;
