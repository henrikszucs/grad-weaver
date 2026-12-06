// The `layers` namespace: the base class that custom layers extend, with what wires layers into
// a graph and what `call` receives; then the built-in layers and their options (input, flatten
// and dense; convolution and pooling; dropout and normalization; embedding and concatenation;
// and for sequences, adding, positions, attention and its padding mask).
// It stays one block in one file, as every namespace does (see src/index.d.ts), hence its length.

import { activations } from "./activations.js";
import { initializers } from "./initializers.js";
import { ops } from "./ops.js";
import { DTypeLike, Shape } from "./shared.js";

export namespace layers {
    /**
     * The options every layer takes. A built-in layer refuses an option it does not have with a
     * TypeError (a misspelt one, say); a class of one's own takes any, and passes them on to
     * `super`.
     */
    export interface LayerOptions {
        /**
         * Default: generated from the type and a counter, e.g. "dense_1". For a custom class
         * the type is its `static typeName`, or else its class name with a small first letter.
         * A name holds no "/" and no control characters (a line end, say).
         */
        name?: string;
        /**
         * `false` freezes the layer's variables. Default: true. A frozen BatchNormalization
         * also keeps its running averages, and normalizes with them while the model trains.
         */
        trainable?: boolean;
        /** Input shape without the batch dimension. Makes this layer a model input. */
        shape?: Shape;
        /** Dtype of the input, used together with `shape`. Default: "float32". */
        dtype?: DTypeLike;
    }

    /** One output of a layer that has several. */
    export interface LayerOutput {
        readonly layer: Layer;
        readonly index: number;
    }

    export type Source = Layer | LayerOutput;

    export interface CallContext {
        /** True while the training graph is built, false for the inference graph. */
        readonly training: boolean;
        /**
         * Adds a term to the training loss, e.g. a weight regularizer. The term is minimised,
         * but it is not part of the losses that `fit` and `evaluate` report: those are the
         * model's `losses`, one per output.
         */
        addLoss(value: ops.SymbolicTensor): void;
        /**
         * Random numbers uniform in [0, 1), float32, of `shape` (which may hold ops.BATCH), new
         * in every training step: the model feeds the number of steps it has trained, so a model
         * resumed from a checkpoint draws what it would have drawn. Each call draws from a
         * stream of its own, named after the layer (its name if it was given one, its position
         * in the model otherwise) and the order of the calls. The same seed (default 0) gives
         * the same numbers on every backend. `evaluate()` and `predict()` draw the numbers of
         * the next training step.
         */
        randomUniform(shape: ops.Dimension[], options?: { seed?: number }): ops.SymbolicTensor;
    }

    /**
     * A layer object belongs to one model at a time: its variables live in that model. It
     * can be used for another model once the first one is disposed.
     */
    export class Layer {
        constructor(options?: LayerOptions);
        readonly name: string;
        readonly trainable: boolean;
        /** Makes the outputs of `sources` the inputs of this layer, in order. Returns this layer. */
        connect(...sources: Source[]): this;
        /** Refers to one output of a layer with several outputs. */
        output(index: number): LayerOutput;
        /**
         * A new node in the graph that uses the same variables as this layer. A
         * BatchNormalization can only be shared if it is frozen (`trainable: false`): the model
         * refuses a shared one that trains, whose nodes would each update its running averages.
         */
        share(options?: { name?: string }): this;

        /** Custom layers: declare variables here. Called once, when the input shapes are known. */
        protected build(inputShapes: Shape[]): void;
        /** Custom layers: emit the layer's ops. Must not store anything on the layer. */
        protected call(
            inputs: ops.SymbolicTensor[],
            ops: ops.OpBuilder,
            context: CallContext
        ): ops.SymbolicTensor | ops.SymbolicTensor[];
        protected addVariable(name: string, shape: Shape, options?: ops.VariableOptions): ops.Variable;
    }

    export interface InputOptions extends LayerOptions {
        shape: Shape;
    }

    /** A model input. */
    export class Input extends Layer {
        constructor(options: InputOptions);
    }

    export class Flatten extends Layer {}

    export interface DenseOptions extends LayerOptions {
        units: number;
        /** Default: none (linear). */
        activation?: activations.Activation;
        /** Default: HeNormal. */
        kernelInitializer?: initializers.Initializer;
        /** Default: Zeros. */
        biasInitializer?: initializers.Initializer;
        /** Default: true. */
        useBias?: boolean;
    }

    /**
     * A fully connected layer, activation(x * kernel + bias), on the last axis of its input:
     * [batch, features] gives [batch, units], and [batch, steps, features] gives
     * [batch, steps, units], with the same weights for every step. Its kernel is
     * [features, units].
     */
    export class Dense extends Layer {
        constructor(options: DenseOptions);
    }

    export interface Conv2DOptions extends LayerOptions {
        /** The number of kernels, which is the number of channels of the result. */
        filters: number;
        /** A number for both axes, or [height, width]. */
        kernelSize: number | [number, number];
        /** Default 1; a number, or [down, across]. */
        strides?: number | [number, number];
        /**
         * "valid" (the default: the kernel stays inside the image, which shrinks) or "same"
         * (zeros around the image keep its size).
         */
        padding?: "valid" | "same";
        /** Default: none (linear). */
        activation?: activations.Activation;
        /** Default: HeNormal. */
        kernelInitializer?: initializers.Initializer;
        /** Default: Zeros. */
        biasInitializer?: initializers.Initializer;
        /** Default: true. */
        useBias?: boolean;
    }

    /**
     * A 2-D convolution over images [batch, height, width, channels] (channels last): each of
     * `filters` kernels looks at every channel of the pixels it covers, and gives one channel of
     * the result. Its kernel is [height, width, input channels, filters].
     */
    export class Conv2D extends Layer {
        constructor(options: Conv2DOptions);
    }

    export interface Pooling2DOptions extends LayerOptions {
        /**
         * The window, a number or [height, width]. Default 2. It moves by its own size, so that
         * windows do not overlap; the image's height and width must be multiples of it.
         */
        poolSize?: number | [number, number];
    }

    /** The largest value of each window and channel; values that tie share the gradient. */
    export class MaxPooling2D extends Layer {
        constructor(options?: Pooling2DOptions);
    }

    /** The mean of each window and channel. */
    export class AveragePooling2D extends Layer {
        constructor(options?: Pooling2DOptions);
    }

    /** The mean of each channel over the whole image: [batch, height, width, channels] becomes [batch, channels]. */
    export class GlobalAveragePooling2D extends Layer {}

    /** The largest value of each channel over the whole image: [batch, channels]. */
    export class GlobalMaxPooling2D extends Layer {}

    export interface DropoutOptions extends LayerOptions {
        /** The share of values set to zero while the model trains, from 0 up to, but not including, 1. */
        rate: number;
        /** Default 0. */
        seed?: number;
    }

    /**
     * While the model trains, sets a share of its input (`rate`) to zero and scales the rest up
     * by 1 / (1 - rate), so that sums keep their expected size; otherwise it passes its input
     * through. Which values it drops follows the seed, the layer, the training step and the
     * position of each value: the same on every backend, and again after a checkpoint is
     * resumed.
     */
    export class Dropout extends Layer {
        constructor(options: DropoutOptions);
    }

    export interface BatchNormalizationOptions extends LayerOptions {
        /** The axis of the features, counting the batch dimension as axis 0. Default -1. */
        axis?: number;
        /** How much of the running averages each training step keeps. Default 0.99. */
        momentum?: number;
        /** Added to the variance, so that a feature that does not vary is not divided by zero. Default 0.001. */
        epsilon?: number;
        /** Shift by a trained beta. Default true. */
        center?: boolean;
        /** Scale by a trained gamma. Default true. */
        scale?: boolean;
    }

    /**
     * Normalizes each feature (an axis, by default the last: the channels of an image) to mean 0
     * and variance 1, then scales and shifts it by trained amounts. While the model trains, the
     * mean and variance are those of the batch, and running averages of them are kept, which
     * are saved with the weights. Otherwise the averages are used, so that the result for a
     * sample does not depend on the rest of its batch. A frozen layer (`trainable: false`) uses
     * its averages while the model trains too, and never updates them, as in Keras: this is how
     * a pretrained part of a model stays fixed. A layer that trains cannot be shared (`share()`
     * throws a TypeError when the model is created): its nodes would each update the averages.
     */
    export class BatchNormalization extends Layer {
        constructor(options?: BatchNormalizationOptions);
    }

    export interface LayerNormalizationOptions extends LayerOptions {
        /**
         * The axis or axes to normalize over, counting the batch dimension as axis 0. Default
         * -1. The trained scale and shift have one value per element of those axes.
         */
        axis?: number | number[];
        /** Added to the variance. Default 0.001. */
        epsilon?: number;
        /** Shift by a trained beta. Default true. */
        center?: boolean;
        /** Scale by a trained gamma. Default true. */
        scale?: boolean;
    }

    /**
     * Normalizes each sample over its features to mean 0 and variance 1, then scales and shifts
     * each feature by trained amounts. It does not depend on the rest of the batch, so it trains
     * and predicts alike.
     */
    export class LayerNormalization extends Layer {
        constructor(options?: LayerNormalizationOptions);
    }

    export interface EmbeddingOptions extends LayerOptions {
        /** The number of rows: indices go from 0 to inputDim - 1. */
        inputDim: number;
        /** The length of each vector. */
        outputDim: number;
        /** Default: RandomUniform (from -0.05 to 0.05). */
        embeddingsInitializer?: initializers.Initializer;
    }

    /**
     * Turns integer indices into trained vectors: index i gives row i of a table of `inputDim`
     * rows of `outputDim` numbers. An input [batch, ...] gives [batch, ..., outputDim]. Float
     * inputs are converted to int32 first; an index outside 0 to inputDim - 1 gives zeros.
     */
    export class Embedding extends Layer {
        constructor(options: EmbeddingOptions);
    }

    export interface ConcatenateOptions extends LayerOptions {
        /** Counting the batch dimension as axis 0, which cannot be joined. Default -1. */
        axis?: number;
    }

    /**
     * Joins its inputs (two or more) along an axis. They must agree on every other dimension;
     * inputs of different dtypes are converted to one that holds them all.
     */
    export class Concatenate extends Layer {
        constructor(options?: ConcatenateOptions);
    }

    /**
     * Adds up its inputs (two or more), element by element: x + layer(x) for a residual
     * connection, as a Transformer block has around its attention and its feed-forward layers.
     * The inputs broadcast against each other as `ops.add` does, and their dtypes promote.
     */
    export class Add extends Layer {
        constructor(options?: LayerOptions);
    }

    export interface PositionEmbeddingOptions extends LayerOptions {
        /** Default: RandomUniform (from -0.05 to 0.05). */
        embeddingsInitializer?: initializers.Initializer;
    }

    /**
     * Adds to each position of a sequence a trained vector of its own, as GPT-2 learns where its
     * tokens are: an input [batch, steps, features] keeps its shape, and step i gets row i of a
     * table [steps, features] added. Put it after an Embedding, so that the layers after it can
     * tell the positions apart (attention by itself cannot).
     */
    export class PositionEmbedding extends Layer {
        constructor(options?: PositionEmbeddingOptions);
    }

    export interface MultiHeadAttentionOptions extends LayerOptions {
        /** The number of heads. */
        heads: number;
        /** The size of each head's queries and keys. */
        keyDim: number;
        /** The size of each head's values. Default: keyDim. */
        valueDim?: number;
        /** The size of the result's last axis. Default: the query's. */
        outputDim?: number;
        /**
         * true: step t sees positions 0 to t only, so that a model that writes a sequence does
         * not see what comes next (Keras's use_causal_mask). Default false.
         */
        causal?: boolean;
        /**
         * true: the last connected input, after the sequences, is a mask that says which
         * positions of the value (and key) each step of the query may look at:
         * [batch, positions], the same for every step (a PaddingMask of the tokens, so that no
         * step looks at padding), or [batch, steps, positions], for each pair. It holds bools, or
         * numbers where any value but 0 means "may look". With `causal` too, a step looks only
         * where both allow it. A step that may look at no position at all weighs every position
         * alike (the softmax of equal scores): its result is finite but means nothing, and such
         * steps are usually padding, whose results the loss ignores. Default false.
         */
        mask?: boolean;
        /** The share of attention weights set to zero while the model trains. Default 0. */
        dropout?: number;
        /** The seed of that dropout. Default 0. */
        seed?: number;
        /** Default: true. */
        useBias?: boolean;
        /** Default: GlorotUniform. */
        kernelInitializer?: initializers.Initializer;
        /** Default: Zeros. */
        biasInitializer?: initializers.Initializer;
    }

    /**
     * Multi-head attention (Vaswani et al. 2017), as Keras's MultiHeadAttention. Connect it to a
     * query sequence [batch, steps, features] for self-attention, or to a query and a value
     * sequence [batch, positions, features] (and a key sequence, which defaults to the value).
     * Each head projects them to queries and keys of `keyDim` numbers and to values of
     * `valueDim`, weighs the values of all positions by softmax(query . key / sqrt(keyDim)), and
     * the heads' results, joined, are projected to [batch, steps, outputDim]. Its kernels are
     * matrices: query, key and value [features, heads * size], output [heads * valueDim,
     * outputDim]. With `mask`, connect a mask after the sequences, such as a PaddingMask.
     */
    export class MultiHeadAttention extends Layer {
        constructor(options: MultiHeadAttentionOptions);
    }

    export interface PaddingMaskOptions extends LayerOptions {
        /** The value that marks padding, a finite number. Default 0. */
        padding?: number;
    }

    /**
     * Which positions of a sequence hold real values: an input [batch, ...] of any dtype
     * (usually token numbers, int32) gives bools of the same shape, true where the value differs
     * from `padding` and false where it equals it, compared exactly (a NaN counts as padding).
     * Connect it to the tokens, and connect it to a MultiHeadAttention with `mask: true` as its
     * last input, so that no step looks at the padding:
     * `new MultiHeadAttention({ heads, keyDim, mask: true }).connect(embedded, new PaddingMask().connect(tokens))`.
     */
    export class PaddingMask extends Layer {
        constructor(options?: PaddingMaskOptions);
    }
}
