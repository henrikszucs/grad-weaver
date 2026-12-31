// Public entry point. The API is declared in index.d.ts: one object, `gw`, the default export,
// whose namespaces are named exports too (`import gw from "gradweaver"`, `import { layers } from
// "gradweaver"` and `require("gradweaver")` all work). What is declared but not implemented yet
// throws an error that says so (notImplemented() in errors.js); at present nothing is.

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
import { CompileError, DeviceRefusedError, GradWeaverError, OutOfMemoryError, ResourceLostError } from "./errors.js";
import {
    Constant, GlorotNormal, GlorotUniform, HeNormal, HeUniform, Identity, Initializer, LecunNormal, LecunUniform, Ones, Orthogonal,
    RandomNormal, RandomUniform, TruncatedNormal, VarianceScaling, Zeros
} from "./initializers/index.js";
import {
    Activation, Add, AdditiveAttention, AlphaDropout, Attention, Average, AveragePooling1D, AveragePooling2D, AveragePooling3D, BatchNormalization,
    Bidirectional, ClassToken, Concatenate, Conv1D, Conv1DTranspose, Conv2D, Conv2DTranspose, Conv3D, Conv3DTranspose, Cropping1D, Cropping2D, Cropping3D,
    Dense, DepthToSpace, DepthwiseConv1D, DepthwiseConv2D, Dot, Dropout, ELU, Embedding, Flatten, GaussianDropout, GaussianNoise, GlobalAveragePooling1D,
    GlobalAveragePooling2D, GlobalAveragePooling3D, GlobalMaxPooling1D, GlobalMaxPooling2D, GlobalMaxPooling3D, GroupNormalization, GroupQueryAttention, GRU,
    Input, Layer, LayerNormalization, LayerScale, LeakyReLU, LSTM, MaxPooling1D, MaxPooling2D, MaxPooling3D, Maximum, Minimum, MultiHeadAttention, Multiply,
    Nested, PaddingMask, Permute, PositionEmbedding, PReLU, ReLU, RepeatVector, Reshape, Resize, RMSNormalization, SeparableConv1D, SeparableConv2D, SimpleRNN,
    Softmax, SpaceToDepth, SpatialDropout1D, SpatialDropout2D, SpatialDropout3D, StochasticDepth, Subtract, TimeDistributed, UnitNormalization,
    ZeroPadding1D, ZeroPadding2D, ZeroPadding3D
} from "./layers/index.js";
import {
    BinaryCrossEntropy, BinaryFocalCrossEntropy, CategoricalHinge, CosineSimilarity, Dice, Hinge, Huber, KLDivergence, LogCosh, Loss,
    MeanAbsoluteError as MeanAbsoluteErrorLoss, MeanAbsolutePercentageError, MeanSquaredError, MeanSquaredLogarithmicError, Poisson, SoftmaxCrossEntropy,
    SoftmaxFocalCrossEntropy, SparseSoftmaxCrossEntropy, SparseSoftmaxFocalCrossEntropy, SquaredHinge, Tversky
} from "./losses/index.js";
import {
    AUC, BinaryAccuracy, CategoricalAccuracy, F1, MeanAbsoluteError, MeanIoU, Metric, Precision, PSNR, Recall, SparseCategoricalAccuracy,
    SparseTopKCategoricalAccuracy, TopKCategoricalAccuracy
} from "./metrics/index.js";
import { create, importModel, Model } from "./model/index.js";
import { offerResources } from "./model/remote/peer.js";
import { readSafetensors, readTensors } from "./data/tensor-files.js";
import { writeTensors } from "./data/write-tensors.js";
import { BytePair, WordPiece } from "./data/tokenizers/index.js";
import { define } from "./ops/define.js";
import { Computation, eager } from "./ops/eager/index.js";
import {
    Adadelta, Adagrad, Adam, Adamax, AdamW, CosineDecay, CosineDecayRestarts, ExponentialDecay, InverseTimeDecay, LearningRateSchedule, Lion, Nadam,
    Optimizer, PiecewiseConstantDecay, PolynomialDecay, RMSprop, SGD
} from "./optimizers/index.js";
import { apply, planOf, suggest } from "./precision/index.js";
import { L1, L1L2, L2, Regularizer } from "./regularizers/index.js";
import { VERSION } from "./version.js";

export const version = VERSION;
export { memory };
export const backend = { addResource, removeResource, isAvailable, listDevices, listResources, registerKernel, interfaceVersion, Channel, createChannel, offerResources };
export const data = { Tensor, Dataset, readTensors, readSafetensors, writeTensors, "tokenizers": { BytePair, WordPiece } };
export const dtypes = { DType, Integer, Float, Codebook, "list": listDTypes };
export const ops = { BATCH, define, eager, Computation };
export const activations = { "define": activationRegistry.define };
export const initializers = {
    Initializer, Zeros, Ones, Constant, RandomUniform, RandomNormal, TruncatedNormal, VarianceScaling,
    GlorotUniform, GlorotNormal, HeNormal, HeUniform, LecunNormal, LecunUniform, Orthogonal, Identity
};
export const regularizers = { Regularizer, L1, L2, L1L2 };
export const layers = {
    Layer, Input, Flatten, Reshape, Permute, RepeatVector, Dense, Conv1D, Conv2D, Conv3D, Conv1DTranspose, Conv2DTranspose, Conv3DTranspose, DepthwiseConv1D,
    DepthwiseConv2D, SeparableConv1D, SeparableConv2D, MaxPooling1D, MaxPooling2D, MaxPooling3D, AveragePooling1D, AveragePooling2D, AveragePooling3D,
    GlobalMaxPooling1D, GlobalMaxPooling2D, GlobalMaxPooling3D, GlobalAveragePooling1D, GlobalAveragePooling2D, GlobalAveragePooling3D, Activation, ReLU,
    LeakyReLU, PReLU, ELU, Softmax, Dropout, SpatialDropout1D, SpatialDropout2D, SpatialDropout3D, StochasticDepth,
    GaussianNoise, GaussianDropout, AlphaDropout, BatchNormalization, LayerNormalization, GroupNormalization, RMSNormalization,
    UnitNormalization, LayerScale, Embedding, PositionEmbedding, ClassToken, Concatenate, Add, Subtract, Multiply, Average, Maximum, Minimum, Dot,
    MultiHeadAttention, GroupQueryAttention, Attention, AdditiveAttention, PaddingMask, SimpleRNN, LSTM, GRU, Bidirectional,
    TimeDistributed, Resize, SpaceToDepth, DepthToSpace, Cropping1D, Cropping2D, Cropping3D, ZeroPadding1D, ZeroPadding2D, ZeroPadding3D, Nested
};
export const losses = {
    Loss, MeanSquaredError, "MeanAbsoluteError": MeanAbsoluteErrorLoss, Huber, LogCosh, MeanSquaredLogarithmicError, MeanAbsolutePercentageError, CosineSimilarity,
    Poisson, SoftmaxCrossEntropy, SparseSoftmaxCrossEntropy, BinaryCrossEntropy, KLDivergence, BinaryFocalCrossEntropy, SoftmaxFocalCrossEntropy,
    SparseSoftmaxFocalCrossEntropy, Hinge, SquaredHinge, CategoricalHinge, Dice, Tversky
};
export const metrics = {
    Metric, PSNR, CategoricalAccuracy, SparseCategoricalAccuracy, TopKCategoricalAccuracy, SparseTopKCategoricalAccuracy, BinaryAccuracy,
    Precision, Recall, F1, AUC, MeanIoU, MeanAbsoluteError
};
export const optimizers = {
    Optimizer, SGD, RMSprop, Adagrad, Adadelta, Adam, AdamW, Adamax, Nadam, Lion,
    "schedules": { LearningRateSchedule, ExponentialDecay, PiecewiseConstantDecay, PolynomialDecay, InverseTimeDecay, CosineDecay, CosineDecayRestarts }
};
export const model = { Model, create, "import": importModel };
export const errors = { GradWeaverError, CompileError, OutOfMemoryError, ResourceLostError, DeviceRefusedError };
export const compiler = { registerRewrite };
export const precision = { planOf, apply, suggest };

const gw = { version, memory, backend, data, dtypes, ops, activations, initializers, regularizers, layers, losses, metrics, optimizers, model, compiler, precision, errors };

export default gw;
