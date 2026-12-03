// Public entry point. The API is declared in index.d.ts: one object, `gw`, the default export,
// whose namespaces are named exports too (`import gw from "gradweaver"`, `import { layers } from
// "gradweaver"` and `require("gradweaver")` all work). What is declared but not implemented yet
// throws an error that says so: compile options other than "kernels", "fusion", "rewrites" and
// "fallback", a fallback to a resource that is not "js", and the "device" option of a "webgpu"
// resource.

import * as activationRegistry from "./activations/index.js";
import { interfaceVersion, registerKernel } from "./backend/plugins.js";
import { addResource, isAvailable, listDevices, listResources, removeResource } from "./backend/registry.js";
import { Channel } from "./backend/remote/channel.js";
import { createChannel } from "./backend/remote/create-channel.js";
import { registerRewrite } from "./compiler/index.js";
import { listDTypes } from "./core/dtype/index.js";
import { BATCH } from "./core/graph/batch.js";
import { memory } from "./core/memory.js";
import { Tensor } from "./core/tensor/index.js";
import { Dataset } from "./data/dataset.js";
import { Codebook, DType, Float, Integer } from "./dtypes/index.js";
import { CompileError, GradWeaverError, OutOfMemoryError, ResourceLostError } from "./errors.js";
import { GlorotUniform, HeNormal, Initializer, Ones, RandomUniform, Zeros } from "./initializers/index.js";
import { Add, AveragePooling2D, BatchNormalization, Concatenate, Conv2D, Dense, Dropout, Embedding, Flatten, GlobalAveragePooling2D, GlobalMaxPooling2D, Input, Layer, LayerNormalization, MaxPooling2D, MultiHeadAttention, PaddingMask, PositionEmbedding } from "./layers/index.js";
import { BinaryCrossEntropy, Loss, MeanSquaredError, SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy } from "./losses/index.js";
import { BinaryAccuracy, CategoricalAccuracy, MeanAbsoluteError, Metric, PSNR, SparseCategoricalAccuracy } from "./metrics/index.js";
import { create, load, Model } from "./model/index.js";
import { offerResources } from "./model/remote/peer.js";
import { define } from "./ops/define.js";
import { Adam, AdamW, Optimizer } from "./optimizers/index.js";
import { apply, planOf, suggest } from "./precision/index.js";
import { VERSION } from "./version.js";

export const version = VERSION;
export { memory };
export const backend = { addResource, removeResource, isAvailable, listDevices, listResources, registerKernel, interfaceVersion, Channel, createChannel, offerResources };
export const data = { Tensor, Dataset };
export const dtypes = { DType, Integer, Float, Codebook, "list": listDTypes };
export const ops = { BATCH, define };
export const activations = { "define": activationRegistry.define };
export const initializers = { Initializer, Zeros, Ones, HeNormal, GlorotUniform, RandomUniform };
export const layers = {
    Layer, Input, Flatten, Dense, Conv2D, MaxPooling2D, AveragePooling2D, GlobalAveragePooling2D, GlobalMaxPooling2D,
    Dropout, BatchNormalization, LayerNormalization, Embedding, PositionEmbedding, Concatenate, Add, MultiHeadAttention, PaddingMask
};
export const losses = { Loss, MeanSquaredError, SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy, BinaryCrossEntropy };
export const metrics = { Metric, PSNR, CategoricalAccuracy, SparseCategoricalAccuracy, BinaryAccuracy, MeanAbsoluteError };
export const optimizers = { Optimizer, Adam, AdamW };
export const model = { Model, create, load };
export const errors = { GradWeaverError, CompileError, OutOfMemoryError, ResourceLostError };
export const compiler = { registerRewrite };
export const precision = { planOf, apply, suggest };

const gw = { version, memory, backend, data, dtypes, ops, activations, initializers, layers, losses, metrics, optimizers, model, compiler, precision, errors };

export default gw;
