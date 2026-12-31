// The `layers` namespace: the base class that custom layers extend, with what wires layers into
// a graph and what `call` receives; then the built-in layers and their options (input, flatten,
// reshaping and dense; convolution in one, two and three axes, transposed, depthwise and
// separable, and pooling; activation layers; dropout and noise; normalization; embedding and the merging
// layers; for sequences, positions, attention, its padding mask and TimeDistributed; and Nested, a
// model inside another).
// It stays one block in one file, as every namespace does (see src/index.d.ts), hence its length.

import { activations } from "./activations.js";
import { initializers } from "./initializers.js";
import { model } from "./model.js";
import { ops } from "./ops.js";
import { regularizers } from "./regularizers.js";
import { DTypeLike, Shape } from "./shared.js";

export namespace layers {
    /**
     * The options every layer takes. A built-in layer refuses an option it does not have with a
     * TypeError (a misspelt one, say), and a true-or-false option that is given anything else
     * ("false", 0; where the option has a default, null stands for it); a class of one's own takes any, and passes them on to `super`.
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
         * Adds a term to the training loss, e.g. of the layer's output (for one of a weight, see
         * `regularizers`). The term is minimised, but it is not part of the losses that `fit` and
         * `evaluate` report: those are the model's `losses`, one per output.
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
        /**
         * Normally distributed random numbers (mean 0, standard deviation 1), float32, of
         * `shape`, drawn as randomUniform's are: new in every training step, from a stream of
         * their own (the op randomNormal), the same on every backend for a seed (default 0).
         */
        randomNormal(shape: ops.Dimension[], options?: { seed?: number }): ops.SymbolicTensor;
        /**
         * In the inference pass of a model created with `generation`: says that the layer's
         * decoding state `name` starts from `value` after this pass, [batch, steps, ...] as
         * `DecodeContext.state` declares it, so that a prompt runs as one pass (attention's keys
         * and values); or gives the value that `DecodeContext.held` holds as `name`. Absent in
         * the other passes.
         */
        readonly prefill?: (name: string, value: ops.SymbolicTensor) => void;
    }

    /**
     * What a layer's `decode` receives: one step of a sequence, at `position`, in a model
     * created with `generation`.
     */
    export interface DecodeContext extends CallContext {
        /** The step's position in the sequence, from 0: an int32 scalar. Reading it gives the model a context of `length` steps. */
        readonly position: ops.SymbolicTensor;
        /** The steps of the model input: the context. */
        readonly length: number;
        /**
         * A state of the layer that the step before left, [batch, ...shape] of `dtype`: zeros
         * at first. A layer asks for each once, and sets it with `setState`.
         */
        state(name: string, shape: ops.Dimension[], dtype: DTypeLike): ops.SymbolicTensor;
        /** What the state `name` is after this step, of its shape and dtype. */
        setState(name: string, value: ops.SymbolicTensor): void;
        /**
         * True for an input of `decode` that does not depend on the input written, in a model
         * created with `generation: { input }`: what a layer that runs once per sequence gave
         * (an encoder's output, a source's padding mask), whole, [batch, ...], as in `call`.
         */
        isHeld(value: ops.SymbolicTensor): boolean;
        /**
         * The value that the layer's `call` gave `CallContext.prefill` as `name` in the
         * inference pass, held: made once per sequence, the same at every step (an attention's
         * keys and values projected from a held sequence). It must not depend on the input
         * written.
         */
        held(name: string): ops.SymbolicTensor;
    }

    export interface LayerVariableOptions extends ops.VariableOptions {
        /** A term of the variable that training minimises, if it trains. Default: none. */
        regularizer?: regularizers.Regularizer | null;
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
         * A new node in the graph that uses the same variables as this layer. State that the
         * layer updates in a training step (`ops.assign()` in `call()`: BatchNormalization's
         * running averages) is updated once per node, one after the other in the order the nodes
         * were connected, each from the result of the one before.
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
        /**
         * True for a layer that treats each step of a sequence on its own, so that its `decode`
         * is its `call`: a class says so with `static stepwise = true`.
         */
        readonly stepwise: boolean;
        /**
         * Custom layers: one step of a sequence, inputs [batch, 1, ...], in a model created with
         * `generation: true`. By default `call`, where the layer is `stepwise`; else it throws, and
         * the model is refused with the layer's name.
         */
        protected decode(
            inputs: ops.SymbolicTensor[],
            ops: ops.OpBuilder,
            context: DecodeContext
        ): ops.SymbolicTensor | ops.SymbolicTensor[];
        /** Custom layers: declares a variable, inside `build`. */
        protected addVariable(name: string, shape: Shape, options?: LayerVariableOptions): ops.Variable;
        /**
         * Custom layers: where `importWeights(file, { layout: "pytorch" })` finds each of the
         * layer's variables, by name: its key under the layer's module, which is the layer's name
         * or what the option `names` gives for it ("bias" is "<module>.bias"), or "" for the
         * module's own key, a parameter of no module of its own. A value is read as it is, or with
         * its axes of size 1 dropped ([1, heads, size] for a variable [heads, size]). Declared on
         * the class: `static pytorchLayout = { "bias": "bias" }`. A variable it does not name is
         * missing; on a layer of the library, it adds to the library's layout or replaces it.
         */
        static readonly pytorchLayout?: { readonly [variable: string]: string };
    }

    export interface InputOptions extends LayerOptions {
        shape: Shape;
    }

    /** A model input. */
    export class Input extends Layer {
        constructor(options: InputOptions);
    }

    export class Flatten extends Layer {}

    export interface ReshapeOptions extends LayerOptions {
        /** The shape of a sample, without the batch dimension. One dimension may be -1, worked out from the others. */
        targetShape: number[];
    }

    /** Gives each sample a new shape with the same number of values: [batch, 784] to [batch, 28, 28, 1]. */
    export class Reshape extends Layer {
        constructor(options: ReshapeOptions);
    }

    export interface PermuteOptions extends LayerOptions {
        /**
         * Each of the axes 1 to n once, in their new order, counting the batch dimension as axis
         * 0 (as in Keras): [2, 1] swaps the two axes of [batch, steps, features].
         */
        dims: number[];
    }

    /** Puts the axes of each sample in another order (the transpose op). */
    export class Permute extends Layer {
        constructor(options: PermuteOptions);
    }

    export interface RepeatVectorOptions extends LayerOptions {
        /** How many times. */
        n: number;
    }

    /** Repeats each sample's vector: [batch, features] becomes [batch, n, features]. */
    export class RepeatVector extends Layer {
        constructor(options: RepeatVectorOptions);
    }

    export interface DenseOptions extends LayerOptions {
        units: number;
        /** Default: none (linear). */
        activation?: activations.Activation;
        /**
         * Tied weights: an Embedding layer of the same model (or a node of one made by `share`),
         * whose table [inputDim, outputDim], transposed, is this layer's kernel, as GPT-2's
         * output layer is its token embedding. `units` must be the table's rows (its inputDim),
         * and the input's last axis its vectors' length (its outputDim). The layer then has no
         * kernel of its own, and takes no `kernelInitializer` or `kernelRegularizer`: the table
         * is the Embedding's one variable, trained by the gradients of both uses, saved and
         * counted once, and trained or frozen as the Embedding's `trainable` says (this layer's
         * `trainable` freezes its bias alone). Usually with `useBias: false`. `importWeights`
         * with PyTorch's layout reads the table at the Embedding's key, or at this layer's
         * `weight` where the file has that alone (GPT-2's `lm_head.weight`). Default: none.
         */
        tiedTo?: Embedding | null;
        /** Default: HeNormal. */
        kernelInitializer?: initializers.Initializer;
        /** A term of the kernel that training minimises. Default: none. */
        kernelRegularizer?: regularizers.Regularizer | null;
        /** Default: Zeros. */
        biasInitializer?: initializers.Initializer;
        /** A term of the bias that training minimises. Default: none. */
        biasRegularizer?: regularizers.Regularizer | null;
        /** Default: true. */
        useBias?: boolean;
    }

    /**
     * A fully connected layer, activation(x * kernel + bias), on the last axis of its input:
     * [batch, features] gives [batch, units], and [batch, steps, features] gives
     * [batch, steps, units], with the same weights for every step. Its kernel is
     * [features, units]; with `tiedTo`, it is an Embedding layer's table, transposed.
     */
    export class Dense extends Layer {
        constructor(options: DenseOptions);
    }

    /**
     * What every convolution layer takes. `Size` is one number per spatial axis: [size] for the
     * layers of sequences [batch, steps, channels] (1-D), [height, width] for those of images
     * [batch, height, width, channels] (2-D), [depth, height, width] for those of volumes
     * [batch, depth, height, width, channels] (3-D). A 1-D layer is a conv2d of an image one row
     * high; a 3-D one a conv3d, made of a conv2d per depth tap of its kernel.
     */
    export interface ConvolutionOptions<Size> extends LayerOptions {
        /** A number for every axis, or one per axis. */
        kernelSize: number | Size;
        /** Default 1; a number, or one per axis. */
        strides?: number | Size;
        /**
         * Default 1; a number, or one per axis: the step between two taps of the kernel, which
         * then covers more of the input with as many weights (a dilated, or atrous, convolution).
         */
        dilationRate?: number | Size;
        /** Default: none (linear). */
        activation?: activations.Activation;
        /** Default: Zeros. */
        biasInitializer?: initializers.Initializer;
        /** A term of the bias that training minimises. Default: none. */
        biasRegularizer?: regularizers.Regularizer | null;
        /** Default: true. */
        useBias?: boolean;
    }

    /**
     * What a convolution's padding holds, PyTorch's padding_mode: "zeros" (the default),
     * "reflect" (the input mirrored about its edges, which are not repeated: PyTorch asks for
     * less padding than the input has positions), "replicate" (its edges repeated) or "circular"
     * (it wraps around). Other than "zeros", the input is padded so by the op pad first.
     */
    export type PaddingMode = "zeros" | "reflect" | "replicate" | "circular";

    /** The options of Conv1D, Conv2D and Conv3D. */
    export interface ConvOptions<Size> extends ConvolutionOptions<Size> {
        /** The number of kernels, which is the number of channels of the result. */
        filters: number;
        /**
         * Default 1. The input channels and the filters are split into this many groups, and
         * each filter looks at its own group's channels only: it must divide both. As many
         * groups as channels is a depthwise convolution.
         */
        groups?: number;
        /** Default: HeNormal. */
        kernelInitializer?: initializers.Initializer;
        /** A term of the kernel that training minimises. Default: none. */
        kernelRegularizer?: regularizers.Regularizer | null;
        /** Default "zeros": what the padding holds. */
        paddingMode?: PaddingMode;
    }

    export interface Conv1DOptions extends ConvOptions<[number]> {
        /**
         * "valid" (the default: the kernel stays inside the sequence, which shrinks), "same"
         * (zeros around it keep its length, with strides of 1) or "causal" (all the zeros before
         * the first step, (kernelSize - 1) · dilationRate of them, so that no step sees a later
         * one, as in WaveNet); or the positions before and after the sequence, as PyTorch's
         * padding: a number for both sides, or [before, after].
         */
        padding?: "valid" | "same" | "causal" | Borders1D;
    }

    /**
     * A 1-D convolution over sequences [batch, steps, channels] (channels last): each of
     * `filters` kernels looks at every channel of the steps it covers (of its group), and gives
     * one channel of the result. Its kernel is [kernelSize, input channels / groups, filters].
     */
    export class Conv1D extends Layer {
        constructor(options: Conv1DOptions);
    }

    export interface Conv2DOptions extends ConvOptions<[number, number]> {
        /**
         * "valid" (the default: the kernel stays inside the image, which shrinks) or "same"
         * (zeros around the image keep its size, with strides of 1); or the rows and columns
         * around the image, as PyTorch's padding (padding: 1 is PyTorch's padding=1): a number
         * for every side, [height, width] for both sides of each, or [[top, bottom], [left,
         * right]].
         */
        padding?: "valid" | "same" | Borders2D;
    }

    /**
     * A 2-D convolution over images [batch, height, width, channels] (channels last): each of
     * `filters` kernels looks at every channel of the pixels it covers (of its group), and gives
     * one channel of the result. Its kernel is [height, width, input channels / groups, filters].
     */
    export class Conv2D extends Layer {
        constructor(options: Conv2DOptions);
    }

    export interface Conv3DOptions extends ConvOptions<[number, number, number]> {
        /**
         * "valid" (the default: the kernel stays inside the volume, which shrinks) or "same"
         * (zeros around the volume keep its size, with strides of 1); or the positions before
         * and after each axis, as PyTorch's padding (Borders3D).
         */
        padding?: "valid" | "same" | Borders3D;
    }

    /**
     * A 3-D convolution over volumes [batch, depth, height, width, channels] (channels last):
     * clips of frames, scans. Each of `filters` kernels looks at every channel of the voxels it
     * covers (of its group), and gives one channel of the result. Its kernel is [depth, height,
     * width, input channels / groups, filters]; one frame deep, it is a Conv2D of each frame.
     */
    export class Conv3D extends Layer {
        constructor(options: Conv3DOptions);
    }

    /** The options of Conv1DTranspose, Conv2DTranspose and Conv3DTranspose. */
    export interface ConvTransposeOptions<Size> extends ConvolutionOptions<Size> {
        /** The number of channels of the result. */
        filters: number;
        /**
         * "valid" (the default) or "same": the padding of the convolution whose transpose this
         * is. With "valid", the result has (size - 1) · strides + max(kernel span, strides)
         * positions; with "same", size · strides. Or that convolution's padding by number, as
         * PyTorch's ConvTranspose padding (Borders1D, 2D, 3D): the result has (size - 1) ·
         * strides + kernel span - before - after + outputPadding positions, as in PyTorch.
         * A transposed convolution pads with zeros alone (it takes no paddingMode).
         */
        padding?: "valid" | "same" | BordersOf<Size>;
        /**
         * Default: null. A number, or one per axis, each less than its stride: the positions the
         * result has after the end, beyond the convolution's padding, which tells apart sizes
         * that convolve to the same size of input. Given, the result has
         * (size - 1) · strides + kernel span + outputPadding positions with "valid", and
         * (size - 1) · strides + (kernel span modulo 2) + outputPadding with "same", as in Keras;
         * after a padding of numbers, PyTorch's output_padding (null: 0).
         */
        outputPadding?: number | Size | null;
        /** Default: HeNormal. */
        kernelInitializer?: initializers.Initializer;
        /** A term of the kernel that training minimises. Default: none. */
        kernelRegularizer?: regularizers.Regularizer | null;
    }

    /**
     * A transposed 1-D convolution (a deconvolution) over sequences [batch, steps, channels],
     * which makes them longer: each step spreads its channels over the steps the kernel covers,
     * `strides` apart. It is the gradient of a Conv1D of the same settings with respect to its
     * input. Its kernel is [kernelSize, filters, input channels].
     */
    export class Conv1DTranspose extends Layer {
        constructor(options: ConvTransposeOptions<[number]>);
    }

    /**
     * A transposed 2-D convolution over images [batch, height, width, channels], which makes
     * them larger, as in decoders and generators. Its kernel is [height, width, filters, input
     * channels].
     */
    export class Conv2DTranspose extends Layer {
        constructor(options: ConvTransposeOptions<[number, number]>);
    }

    /**
     * A transposed 3-D convolution over volumes [batch, depth, height, width, channels], which
     * makes them larger. Its kernel is [depth, height, width, filters, input channels].
     */
    export class Conv3DTranspose extends Layer {
        constructor(options: ConvTransposeOptions<[number, number, number]>);
    }

    /** The options of DepthwiseConv1D and DepthwiseConv2D. */
    export interface DepthwiseConvOptions<Size> extends ConvolutionOptions<Size> {
        /** "valid" (the default) or "same", or the padding by number, as PyTorch's (Borders1D, 2D). */
        padding?: "valid" | "same" | BordersOf<Size>;
        /** Default "zeros": what the padding holds. */
        paddingMode?: PaddingMode;
        /** Default 1: the channels of the result for each input channel. */
        depthMultiplier?: number;
        /** Default: HeNormal. */
        depthwiseInitializer?: initializers.Initializer;
        /** A term of the depthwise kernel that training minimises. Default: none. */
        depthwiseRegularizer?: regularizers.Regularizer | null;
    }

    /**
     * A depthwise 1-D convolution over sequences [batch, steps, channels]: each channel
     * convolved on its own with `depthMultiplier` kernels, which give its channels of the result
     * (input channel c's m-th at c · depthMultiplier + m), as conv2d does with as many groups as
     * channels. Its kernel is conv2d's of those groups, [kernelSize, 1, channels ·
     * depthMultiplier]: Keras's [kernelSize, channels, depthMultiplier], in the same order.
     */
    export class DepthwiseConv1D extends Layer {
        constructor(options: DepthwiseConvOptions<[number]>);
    }

    /**
     * A depthwise 2-D convolution over images [batch, height, width, channels], the first half
     * of the blocks of MobileNet. Its kernel is [height, width, 1, channels · depthMultiplier]:
     * Keras's [height, width, channels, depthMultiplier], in the same order.
     */
    export class DepthwiseConv2D extends Layer {
        constructor(options: DepthwiseConvOptions<[number, number]>);
    }

    /** The options of SeparableConv1D and SeparableConv2D. */
    export interface SeparableConvOptions<Size> extends DepthwiseConvOptions<Size> {
        /** The number of channels of the result. */
        filters: number;
        /** Default: HeNormal. */
        pointwiseInitializer?: initializers.Initializer;
        /** A term of the pointwise kernel that training minimises. Default: none. */
        pointwiseRegularizer?: regularizers.Regularizer | null;
    }

    /**
     * A depthwise separable 1-D convolution: a depthwise convolution (its strides, padding and
     * dilation), then a pointwise 1 x 1 convolution of its channels to `filters`, then the bias
     * and the activation. Its weights are `depthwiseKernel` [kernelSize, 1, channels ·
     * depthMultiplier], `pointwiseKernel` [1, channels · depthMultiplier, filters] and `bias`.
     */
    export class SeparableConv1D extends Layer {
        constructor(options: SeparableConvOptions<[number]>);
    }

    /**
     * A depthwise separable 2-D convolution: about what a Conv2D of the same kernel does, with
     * far fewer weights and multiplications. Its weights are `depthwiseKernel` [height, width, 1,
     * channels · depthMultiplier], `pointwiseKernel` [1, 1, channels · depthMultiplier, filters]
     * and `bias`.
     */
    export class SeparableConv2D extends Layer {
        constructor(options: SeparableConvOptions<[number, number]>);
    }

    /** The options of the pooling layers over windows, of one, two or three spatial axes. */
    export interface PoolingOptions<Size> extends LayerOptions {
        /** The window, a number or one per spatial axis. Default 2. */
        poolSize?: number | Size;
        /**
         * The step between two windows, a number or one per spatial axis. Default: the window,
         * so that windows do not overlap.
         */
        strides?: number | Size | null;
        /**
         * "valid" (the default): windows inside the input, a rest at the end left out. "same":
         * windows also over the input's edges, ceil(size / stride) of them along each axis, as a
         * convolution's kernel goes (an odd padding puts its extra position after the input); a
         * position outside the input never counts. Or the padding before and after each axis by
         * number, as PyTorch's (Borders1D, 2D, 3D), each side smaller than the window.
         */
        padding?: "valid" | "same" | BordersOf<Size>;
        /**
         * Default false. True keeps a last window that only partly fits, where it starts inside
         * the input or its padding before, as PyTorch's ceil_mode: ceil((size + padding - window)
         * / stride) + 1 windows along each axis in place of floor's.
         */
        ceilMode?: boolean;
    }

    /** The options of MaxPooling2D. */
    export type Pooling2DOptions = PoolingOptions<[number, number]>;

    /** The options of AveragePooling1D, 2D and 3D. */
    export interface AveragePoolingOptions<Size> extends PoolingOptions<Size> {
        /**
         * Default false: each window's mean is over its positions inside the input, as Keras's.
         * True: over its padding too, as PyTorch's count_include_pad (PyTorch's default), but
         * not over what a last window of ceilMode reaches past the padding.
         */
        countPadding?: boolean;
    }

    /**
     * The largest value of each window and channel of sequences [batch, steps, channels]: the op
     * maxPool. NaN if the window holds one; values that tie share the gradient.
     */
    export class MaxPooling1D extends Layer {
        constructor(options?: PoolingOptions<[number]>);
    }

    /** The largest value of each window and channel of images [batch, height, width, channels]. */
    export class MaxPooling2D extends Layer {
        constructor(options?: Pooling2DOptions);
    }

    /** The largest value of each window and channel of volumes [batch, depth, height, width, channels]. */
    export class MaxPooling3D extends Layer {
        constructor(options?: PoolingOptions<[number, number, number]>);
    }

    /**
     * The mean of each window and channel of sequences, over the window's positions inside the
     * input (and its padding, with countPadding): the op avgPool.
     */
    export class AveragePooling1D extends Layer {
        constructor(options?: AveragePoolingOptions<[number]>);
    }

    /** The mean of each window and channel of images. */
    export class AveragePooling2D extends Layer {
        constructor(options?: AveragePoolingOptions<[number, number]>);
    }

    /** The mean of each window and channel of volumes. */
    export class AveragePooling3D extends Layer {
        constructor(options?: AveragePoolingOptions<[number, number, number]>);
    }

    /** The options of the global pooling layers. */
    export interface GlobalPoolingOptions extends LayerOptions {
        /**
         * Default false: the result is [batch, channels]. true keeps the spatial axes, each of
         * size 1: [batch, 1, channels] of a sequence, [batch, 1, 1, channels] of an image.
         */
        keepDims?: boolean;
    }

    /** The largest value of each channel over the whole sequence: [batch, steps, channels] becomes [batch, channels]. */
    export class GlobalMaxPooling1D extends Layer {
        constructor(options?: GlobalPoolingOptions);
    }

    /** The largest value of each channel over the whole image: [batch, channels]. */
    export class GlobalMaxPooling2D extends Layer {
        constructor(options?: GlobalPoolingOptions);
    }

    /** The largest value of each channel over the whole volume: [batch, channels]. */
    export class GlobalMaxPooling3D extends Layer {
        constructor(options?: GlobalPoolingOptions);
    }

    /** The mean of each channel over the whole sequence: [batch, steps, channels] becomes [batch, channels]. */
    export class GlobalAveragePooling1D extends Layer {
        constructor(options?: GlobalPoolingOptions);
    }

    /** The mean of each channel over the whole image: [batch, height, width, channels] becomes [batch, channels]. */
    export class GlobalAveragePooling2D extends Layer {
        constructor(options?: GlobalPoolingOptions);
    }

    /** The mean of each channel over the whole volume: [batch, channels]. */
    export class GlobalAveragePooling3D extends Layer {
        constructor(options?: GlobalPoolingOptions);
    }

    export interface ResizeOptions extends LayerOptions {
        /** The result's size along each spatial axis: one number for all, or one per axis. Either this or `scale`. */
        size?: number | number[];
        /**
         * A factor per spatial axis (or one for all), any number above 0: the result's size is
         * floor(size · scale), at least 1. Either this or `size`.
         */
        scale?: number | number[];
        /** The filter: "linear" by default (see ops.ResampleMethod). */
        method?: ops.ResampleMethod;
        /** When shrinking, widen the filter by the scale so that every position counts. Default true; nearest and area ignore it. */
        antialias?: boolean;
    }

    /**
     * Scales sequences, images or volumes [batch, ...axes, channels] (one to three spatial axes)
     * up or down, to a size or by a factor: the op resize, as TensorFlow 2's tf.image.resize. In
     * place of Keras's Resizing and of UpSampling1D, 2D and 3D (Resize with "nearest" and a whole
     * `scale`); with antialiasing, it shrinks as blur pooling does.
     */
    export class Resize extends Layer {
        constructor(options: ResizeOptions);
    }

    export interface BlocksOptions extends LayerOptions {
        /** The side of a block of pixels, a whole number of at least 1. */
        blockSize: number;
    }

    /**
     * Each block of blockSize x blockSize pixels of images [batch, height, width, channels] as
     * the channels of one pixel, in TensorFlow's order: [batch, height / b, width / b, b · b ·
     * channels]. PyTorch's PixelUnshuffle orders the channels the other way.
     */
    export class SpaceToDepth extends Layer {
        constructor(options: BlocksOptions);
    }

    /** The channels of each pixel as a block of blockSize x blockSize pixels: SpaceToDepth undone (as PixelShuffle, in TensorFlow's order). */
    export class DepthToSpace extends Layer {
        constructor(options: BlocksOptions);
    }

    /**
     * Rows at the edges of each spatial axis, as Keras's ZeroPadding and PyTorch's padding give
     * them: one number for every side; for a sequence, [before, after]; otherwise one number per
     * axis (for both its sides) or a pair [before, after] per axis.
     */
    export type Borders1D = number | [number, number];
    export type Borders2D = number | [number, number] | [[number, number], [number, number]];
    export type Borders3D = number | [number, number, number] | [[number, number], [number, number], [number, number]];
    /** The rows at the edges of the axes a size lists: Borders1D, 2D or 3D. */
    export type BordersOf<Size> = Size extends [number] ? Borders1D : Size extends [number, number] ? Borders2D : Borders3D;

    /** The options of Cropping1D, 2D and 3D: the rows `cropping` cuts. */
    export interface CroppingOptions<B> extends LayerOptions {
        cropping?: B;
    }

    /** The options of ZeroPadding1D, 2D and 3D: the rows of zeros `padding` adds. */
    export interface ZeroPaddingOptions<B> extends LayerOptions {
        padding?: B;
    }

    /** Cuts rows from the start and the end of each sequence [batch, steps, channels]: `cropping`, default 1. */
    export class Cropping1D extends Layer {
        constructor(options?: CroppingOptions<Borders1D>);
    }

    /** Cuts rows and columns from the edges of each image: `cropping`, [[top, bottom], [left, right]] or less; default 0. */
    export class Cropping2D extends Layer {
        constructor(options?: CroppingOptions<Borders2D>);
    }

    /** Cuts from the edges of each volume, along depth, height and width: `cropping`, default 1. */
    export class Cropping3D extends Layer {
        constructor(options?: CroppingOptions<Borders3D>);
    }

    /** Adds zeros at the start and the end of each sequence: `padding`, default 1. */
    export class ZeroPadding1D extends Layer {
        constructor(options?: ZeroPaddingOptions<Borders1D>);
    }

    /** Adds rows and columns of zeros around each image: `padding`, [[top, bottom], [left, right]] or less; default 1. */
    export class ZeroPadding2D extends Layer {
        constructor(options?: ZeroPaddingOptions<Borders2D>);
    }

    /** Adds zeros around each volume, along depth, height and width: `padding`, default 1. */
    export class ZeroPadding3D extends Layer {
        constructor(options?: ZeroPaddingOptions<Borders3D>);
    }

    export interface ActivationOptions extends LayerOptions {
        /** A registered name, such as "tanh", or a function (x, ops) => value. */
        activation: activations.Activation;
    }

    /** Applies an activation. */
    export class Activation extends Layer {
        constructor(options: ActivationOptions);
    }

    export interface ReLUOptions extends LayerOptions {
        /** The largest result, from 0 up. Default: none. */
        maxValue?: number;
        /** The slope below the threshold, from 0 up. Default 0. */
        negativeSlope?: number;
        /** Where the slope changes. Default 0. */
        threshold?: number;
    }

    /**
     * ReLU with Keras's options: x from `threshold` up, at most `maxValue`, and
     * negativeSlope · (x − threshold) below the threshold. Without them it is the relu op. Like
     * every activation layer it calculates on floats: an integer or bool input becomes float32,
     * and a float keeps its dtype.
     */
    export class ReLU extends Layer {
        constructor(options?: ReLUOptions);
    }

    export interface LeakyReLUOptions extends LayerOptions {
        /** From 0 up. Default 0.3, Keras's (the "leakyRelu" activation's is 0.2). */
        negativeSlope?: number;
    }

    /** x where it is above 0, and negativeSlope · x elsewhere. */
    export class LeakyReLU extends Layer {
        constructor(options?: LeakyReLUOptions);
    }

    export interface PReLUOptions extends LayerOptions {
        /** Default: Zeros, so that it starts as ReLU. */
        alphaInitializer?: initializers.Initializer;
        /** A term of the slopes that training minimises. Default: none. */
        alphaRegularizer?: regularizers.Regularizer | null;
        /**
         * The axes that share one slope, counting the batch dimension as axis 0: [1, 2] gives an
         * image one slope per channel. Default: none, a slope per element of a sample.
         */
        sharedAxes?: number | number[];
    }

    /** LeakyReLU whose slopes are trained: relu(x) − alpha · relu(−x). Its variable is `alpha`. */
    export class PReLU extends Layer {
        constructor(options?: PReLUOptions);
    }

    export interface ELUOptions extends LayerOptions {
        /** Default 1. */
        alpha?: number;
    }

    /** x from 0 up, and alpha · (exp(x) − 1) below 0 (the elu op). */
    export class ELU extends Layer {
        constructor(options?: ELUOptions);
    }

    export interface SoftmaxOptions extends LayerOptions {
        /** Counting the batch dimension as axis 0, which it cannot be. Default -1. */
        axis?: number;
    }

    /** Turns scores into probabilities that add up to 1 along an axis (the softmax op). */
    export class Softmax extends Layer {
        constructor(options?: SoftmaxOptions);
    }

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

    /**
     * Dropout of whole channels while the model trains, as Keras's SpatialDropout1D: a channel of
     * a sample is dropped at every step, or kept at every one. For sequences
     * [batch, steps, channels].
     */
    export class SpatialDropout1D extends Dropout {}

    /** Dropout of whole channels of images, [batch, height, width, channels]. */
    export class SpatialDropout2D extends Dropout {}

    /** Dropout of whole channels of volumes, [batch, depth, height, width, channels]. */
    export class SpatialDropout3D extends Dropout {}

    export interface StochasticDepthOptions extends DropoutOptions {
        /** "row" (the default): a draw per sample; "batch": one draw for the whole batch. */
        mode?: "row" | "batch";
    }

    /**
     * Stochastic depth, as torchvision's StochasticDepth: while the model trains, drops its whole
     * input with probability `rate`, of each sample apart ("row") or of the whole batch, and
     * scales what it keeps by 1 / (1 - rate); otherwise it passes its input through. It goes on
     * a residual branch, before the sum, so that a dropped branch leaves the sum its shortcut.
     * Its draws follow the seed, the layer and the step, as Dropout's: the same on every backend
     * and after a checkpoint is resumed, but not PyTorch's.
     */
    export class StochasticDepth extends Dropout {
        constructor(options: StochasticDepthOptions);
    }

    export interface GaussianNoiseOptions extends LayerOptions {
        /** The standard deviation of the noise, from 0 up. */
        stddev: number;
        /** Default 0. */
        seed?: number;
    }

    /**
     * Adds normally distributed noise to every value while the model trains, and passes its input
     * through otherwise. Its draws follow the seed, the layer and the step, as Dropout's.
     */
    export class GaussianNoise extends Layer {
        constructor(options: GaussianNoiseOptions);
    }

    /**
     * Multiplies every value by normal noise of mean 1 and deviation sqrt(rate / (1 - rate))
     * while the model trains: a smooth dropout. It passes its input through otherwise.
     */
    export class GaussianDropout extends Layer {
        constructor(options: DropoutOptions);
    }

    /**
     * Dropout for networks of SELU activations, as Keras's AlphaDropout: while the model trains,
     * a share `rate` of the values becomes SELU's smallest output, and an affine map keeps the
     * mean and variance. It passes its input through otherwise.
     */
    export class AlphaDropout extends Layer {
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
        /**
         * What the running average of the variance takes: "batch" (the default), the batch's
         * variance, as Keras's layer; or "unbiased", its unbiased estimate, n / (n - 1) times it
         * for the n values a feature has in the batch, as PyTorch's `running_var`. Both
         * normalize with the batch's own variance while the model trains.
         */
        movingVariance?: "batch" | "unbiased";
    }

    /**
     * Normalizes each feature (an axis, by default the last: the channels of an image) to mean 0
     * and variance 1, then scales and shifts it by trained amounts. While the model trains, the
     * mean and variance are those of the batch, and running averages of them are kept, which
     * are saved with the weights (of the variance, as `movingVariance` says). Otherwise the averages are used, so that the result for a
     * sample does not depend on the rest of its batch. A frozen layer (`trainable: false`) uses
     * its averages while the model trains too, and never updates them, as in Keras: this is how
     * a pretrained part of a model stays fixed. A layer on several paths (`share()`) normalizes
     * each with the statistics of its own batch and updates the averages once per path, in the
     * order the paths were connected, as a PyTorch module called several times in a step does;
     * in a model with `phases`, the phase that trains the layer does, by the paths its
     * objectives run through.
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

    export interface GroupNormalizationOptions extends LayerOptions {
        /** How many groups the channels form; it must divide their number. Default 32. */
        groups?: number;
        /** The axis of the channels, counting the batch dimension as axis 0. Default -1. */
        axis?: number;
        /** Added to the variance. Default 0.001. */
        epsilon?: number;
        /** Shift by a trained beta, one per channel. Default true. */
        center?: boolean;
        /** Scale by a trained gamma, one per channel. Default true. */
        scale?: boolean;
    }

    /**
     * Splits the channels into groups and normalizes each group of each sample to mean 0 and
     * variance 1, over its channels and every other axis but the batch; then scales and shifts
     * each channel by trained amounts. It trains and predicts alike. One group normalizes a
     * whole sample; as many groups as channels is instance normalization.
     */
    export class GroupNormalization extends Layer {
        constructor(options?: GroupNormalizationOptions);
    }

    export interface RMSNormalizationOptions extends LayerOptions {
        /** The axis or axes, counting the batch dimension as axis 0. Default -1. */
        axis?: number | number[];
        /** Added to the mean square. Default 1e-6. */
        epsilon?: number;
    }

    /**
     * Divides each sample's features by their root mean square, then scales each by a trained
     * amount (its variable `scale`, one per element of the axes): x / sqrt(mean(x²) + epsilon) ·
     * scale. It does not move the mean.
     */
    export class RMSNormalization extends Layer {
        constructor(options?: RMSNormalizationOptions);
    }

    export interface UnitNormalizationOptions extends LayerOptions {
        /** The axis or axes, counting the batch dimension as axis 0. Default -1. */
        axis?: number | number[];
    }

    /**
     * Divides each sample's vector by its length, so that its length becomes 1: x times the
     * smaller of 1 / length and 1e12, so that zeros stay zeros. It has no weights.
     */
    export class UnitNormalization extends Layer {
        constructor(options?: UnitNormalizationOptions);
    }

    export interface EmbeddingOptions extends LayerOptions {
        /** The number of rows: indices go from 0 to inputDim - 1. */
        inputDim: number;
        /** The length of each vector. */
        outputDim: number;
        /** Default: RandomUniform (from -0.05 to 0.05). */
        embeddingsInitializer?: initializers.Initializer;
        /** A term of the table that training minimises. Default: none. */
        embeddingsRegularizer?: regularizers.Regularizer | null;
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

    /** The first input minus the second (exactly two), element by element. */
    export class Subtract extends Layer {
        constructor(options?: LayerOptions);
    }

    /** The product of two or more inputs, element by element. */
    export class Multiply extends Layer {
        constructor(options?: LayerOptions);
    }

    /**
     * The mean of two or more inputs, element by element; the mean of integers is a float32,
     * each integer cast before the sum (Keras on TensorFlow adds them first, in their own dtype,
     * where the sum of two uint8 values wraps).
     */
    export class Average extends Layer {
        constructor(options?: LayerOptions);
    }

    /** The largest of two or more inputs, element by element (NaN where one is NaN). */
    export class Maximum extends Layer {
        constructor(options?: LayerOptions);
    }

    /** The smallest of two or more inputs, element by element (NaN where one is NaN). */
    export class Minimum extends Layer {
        constructor(options?: LayerOptions);
    }

    export interface DotOptions extends LayerOptions {
        /** The axis of the product, or one for each input, counting the batch dimension as axis 0. */
        axes: number | [number, number];
        /** Divide each input by its length along its axis first (at least 1e-7, as in Keras): the result is then a cosine. Default false. */
        normalize?: boolean;
    }

    /**
     * For each sample, the dot product of two inputs along an axis of each: the sum of their
     * elements multiplied in pairs. The result has the other axes of the first input, then those
     * of the second: [batch, n] and [batch, n] give [batch, 1], and [batch, m, n] and
     * [batch, n, k] with axes [2, 1] give [batch, m, k], as Keras's Dot.
     */
    export class Dot extends Layer {
        constructor(options: DotOptions);
    }

    export interface PositionEmbeddingOptions extends LayerOptions {
        /** Default: RandomUniform (from -0.05 to 0.05). */
        embeddingsInitializer?: initializers.Initializer;
        /** A term of the table that training minimises. Default: none. */
        embeddingsRegularizer?: regularizers.Regularizer | null;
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

    export interface ClassTokenOptions extends LayerOptions {
        /** Of the vector. Default: Zeros, as torchvision's vision transformer. */
        initializer?: initializers.Initializer;
        /** A term of the vector that training minimises. Default: none. */
        regularizer?: regularizers.Regularizer | null;
    }

    /**
     * A trained vector, `token`, put before each sample's steps: [batch, steps, features] gives
     * [batch, 1 + steps, features], the vector first. A vision transformer's class token, whose
     * output the classifier reads (torchvision's `class_token`, transformers' `cls_token`). Its
     * vector is cast to its input's dtype.
     */
    export class ClassToken extends Layer {
        constructor(options?: ClassTokenOptions);
    }

    export interface LayerScaleOptions extends LayerOptions {
        /** Every factor's starting value. Default 1e-6, as torchvision's ConvNeXt. */
        initialValue?: number;
        /** A term of the factors that training minimises. Default: none. */
        regularizer?: regularizers.Regularizer | null;
    }

    /**
     * The input times a trained factor per channel (the last axis), `gamma`, which starts at
     * `initialValue`: a residual branch that starts small, as torchvision's ConvNeXt and timm's
     * vision transformers scale theirs. Any input [batch, ..., channels]; its factors are cast to
     * its dtype.
     */
    export class LayerScale extends Layer {
        constructor(options?: LayerScaleOptions);
    }

    /** The settings of rotary positions (`rotary` of the attention layers). */
    export interface RotaryOptions {
        /**
         * Pair i of a head of `size` numbers is turned by position * base^(-2i / size): the
         * larger the base, the slower the last pairs turn. A number above 1. Default 10000.
         */
        base?: number;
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
        /**
         * Rotary positions (RoFormer, Su et al. 2021), as Llama has them: true, or
         * `{ base }` for a base other than 10000. Each head's queries and keys are rotated by
         * their positions before they are scored, so that a score depends on how far apart a
         * step and a position are, and the model needs no PositionEmbedding. Feature i of the
         * first half of a head and feature i of its second half are a pair (as in Hugging
         * Face's Llama, whose weights fit), turned at position p by the angle
         * p * base^(-2i / keyDim): (a, b) becomes (a cos - b sin, b cos + a sin). The queries
         * turn by their steps, counted from 0, and the keys by their own positions, also those
         * of another sequence. `keyDim` must be even. The values and the weights are not
         * changed. In the decoding pass of a model with `generation`, a step is turned by its
         * position in the context. Default false.
         */
        rotary?: boolean | RotaryOptions;
        /** Default: true. */
        useBias?: boolean;
        /** Default: GlorotUniform. */
        kernelInitializer?: initializers.Initializer;
        /** A term of the kernel that training minimises. Default: none. */
        kernelRegularizer?: regularizers.Regularizer | null;
        /** Default: Zeros. */
        biasInitializer?: initializers.Initializer;
        /** A term of the bias that training minimises. Default: none. */
        biasRegularizer?: regularizers.Regularizer | null;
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

    export interface GroupQueryAttentionOptions extends LayerOptions {
        /** The size of each head's queries, keys and values. */
        headDim: number;
        /** The number of query heads. */
        queryHeads: number;
        /**
         * The number of key and value heads, which must divide queryHeads: each serves
         * queryHeads / keyValueHeads query heads. One gives multi-query attention; as many as
         * the query heads, MultiHeadAttention.
         */
        keyValueHeads: number;
        /** As MultiHeadAttention's: step t sees positions 0 to t only. Default false. */
        causal?: boolean;
        /** As MultiHeadAttention's: the last connected input is a mask. Default false. */
        mask?: boolean;
        /** The share of attention weights set to zero while the model trains. Default 0. */
        dropout?: number;
        /** The seed of that dropout. Default 0. */
        seed?: number;
        /**
         * As MultiHeadAttention's: rotary positions, true or `{ base }`; `headDim` must be even.
         * Default false.
         */
        rotary?: boolean | RotaryOptions;
        /** Default: true. */
        useBias?: boolean;
        /** Default: GlorotUniform. */
        kernelInitializer?: initializers.Initializer;
        /** A term of the kernel that training minimises. Default: none. */
        kernelRegularizer?: regularizers.Regularizer | null;
        /** Default: Zeros. */
        biasInitializer?: initializers.Initializer;
        /** A term of the bias that training minimises. Default: none. */
        biasRegularizer?: regularizers.Regularizer | null;
    }

    /**
     * Grouped-query attention (Ainslie et al. 2023), as Keras's GroupQueryAttention:
     * MultiHeadAttention in which several query heads share one key and value head, as in recent
     * language models, so that a long sequence has fewer keys and values to compute and keep.
     * Connected as MultiHeadAttention is. The query is projected to queryHeads heads of headDim
     * numbers, the key and the value to keyValueHeads heads each; query heads 0 to r - 1
     * (r = queryHeads / keyValueHeads) use key and value head 0, the next r head 1, and so on. The
     * heads' results, joined, are projected to the query's features. Its kernels are matrices:
     * query [features, queryHeads * headDim], key and value [features, keyValueHeads * headDim],
     * output [queryHeads * headDim, features].
     */
    export class GroupQueryAttention extends Layer {
        constructor(options: GroupQueryAttentionOptions);
    }

    export interface ScoredAttentionOptions extends LayerOptions {
        /** As MultiHeadAttention's: step t sees positions 0 to t only. Default false. */
        causal?: boolean;
        /**
         * As MultiHeadAttention's: the last connected input, after the sequences, is a mask of
         * which positions each step may look at, [batch, positions] or [batch, steps, positions].
         * Default false.
         */
        mask?: boolean;
        /** The share of attention weights set to zero while the model trains. Default 0. */
        dropout?: number;
        /** The seed of that dropout. Default 0. */
        seed?: number;
    }

    export interface AttentionOptions extends ScoredAttentionOptions {
        /**
         * true: a trained number, starting at 1, multiplies the scores (with "concat", the sums
         * inside tanh). Default false.
         */
        useScale?: boolean;
        /**
         * How a step of the query scores a position of the key: "dot", their dot product
         * (Luong's attention), or "concat", the sum over the features of tanh of their sum,
         * times a trained number (concatScoreWeight). Default "dot".
         */
        scoreMode?: "dot" | "concat";
    }

    /**
     * Dot-product attention, as Keras's Attention: one head, and no projections of its own.
     * Connected as MultiHeadAttention is, to a query [batch, steps, features], and optionally a
     * value [batch, positions, valueFeatures] and a key [batch, positions, features] (the value
     * defaults to the query, the key to the value): each step of the query takes the values,
     * weighed by softmax over the positions of its scores against the key. The result is
     * [batch, steps, valueFeatures]. The query and the key need one number of features; Dense
     * layers before it project them where they differ. A step whose mask leaves it no position
     * weighs all positions alike, as MultiHeadAttention does (Keras's Attention and
     * AdditiveAttention give zeros there).
     */
    export class Attention extends Layer {
        constructor(options?: AttentionOptions);
    }

    export interface AdditiveAttentionOptions extends ScoredAttentionOptions {
        /**
         * true: a trained vector of one number per feature (starting GlorotUniform) weighs the
         * features of the scores; false: they are added as they are. Default true.
         */
        useScale?: boolean;
    }

    /**
     * Additive attention (Bahdanau's), as Keras's AdditiveAttention: as Attention, but each step
     * of the query scores each position of the key by sum(scale * tanh(query + key)) over the
     * features. Like Keras's, it has no projections of its own: Dense layers before it make them.
     */
    export class AdditiveAttention extends Layer {
        constructor(options?: AdditiveAttentionOptions);
    }

    export interface PaddingMaskOptions extends LayerOptions {
        /** The value that marks padding, a finite number. Default 0. */
        padding?: number;
    }

    /**
     * Which positions of a sequence hold real values: an input [batch, ...] of any dtype
     * (usually token numbers, int32) gives bools of the same shape, true where the value differs
     * from `padding` and false where it equals it, compared exactly (a NaN counts as padding).
     * Connect it to the tokens, and connect it to an attention layer (or a recurrent one) with
     * `mask: true` as its last input, so that no step looks at the padding:
     * `new MultiHeadAttention({ heads, keyDim, mask: true }).connect(embedded, new PaddingMask().connect(tokens))`.
     */
    export class PaddingMask extends Layer {
        constructor(options?: PaddingMaskOptions);
    }

    export interface RecurrentOptions extends LayerOptions {
        /** The size of the state, and of each step's output. */
        units: number;
        /** Of the state (and of an LSTM's cell). Default "tanh". */
        activation?: activations.Activation;
        /** Default true. */
        useBias?: boolean;
        /** Of the input's weights, the kernel [features, gates * units]. Default GlorotUniform. */
        kernelInitializer?: initializers.Initializer;
        /** A term of the kernel that training minimises. Default: none. */
        kernelRegularizer?: regularizers.Regularizer | null;
        /** Of the state's weights, the recurrent kernel [units, gates * units]. Default Orthogonal. */
        recurrentInitializer?: initializers.Initializer;
        /** A term of the recurrent kernel that training minimises. Default: none. */
        recurrentRegularizer?: regularizers.Regularizer | null;
        /** Default Zeros. */
        biasInitializer?: initializers.Initializer;
        /** A term of the bias that training minimises. Default: none. */
        biasRegularizer?: regularizers.Regularizer | null;
        /** true: the output of every step, [batch, steps, units]; false: of the last, [batch, units]. Default false. */
        returnSequences?: boolean;
        /**
         * true: the states after the last step are outputs too, after the output (an LSTM's:
         * its output and its cell; the others': their output). Reach them with
         * `layer.output(1)`, ... Default false.
         */
        returnState?: boolean;
        /**
         * true: reads the sequence from its last step to its first, and gives the outputs of
         * `returnSequences` in that order. Default false.
         */
        goBackwards?: boolean;
        /**
         * true: the last connected input, after the sequence, says which steps hold real values:
         * [batch, steps] of bools, or of numbers where 0 means padding (a PaddingMask of the
         * tokens). A masked step keeps the states as they were, and its output is the output
         * before it (zeros before the first real step), as in Keras. Default false.
         */
        mask?: boolean;
    }

    export interface SimpleRNNOptions extends RecurrentOptions {
        /**
         * true: two biases, the input's and the state's, as PyTorch's nn.RNN has (`bias_ih`
         * and `bias_hh`): the bias is [2, units], and the two add up to the one bias it is
         * otherwise. Default false.
         */
        recurrentBias?: boolean;
    }

    /**
     * The simplest recurrent layer: a sequence [batch, steps, features] is read step by step,
     * and each step's state is activation(input · kernel + bias + state before · recurrent
     * kernel), which is also its output. The layer is unrolled: each step becomes ops of the
     * model, so very long sequences make a large model (a "many-ops" diagnostic says so).
     */
    export class SimpleRNN extends Layer {
        constructor(options: SimpleRNNOptions);
    }

    export interface LSTMOptions extends RecurrentOptions {
        /** Of the gates. Default "sigmoid". */
        recurrentActivation?: activations.Activation;
        /**
         * true: the forget gate's bias starts at 1, so the cell keeps what it holds at first
         * (of two biases, the input's does). Default true.
         */
        unitForgetBias?: boolean;
        /**
         * true: two biases, the input's and the state's, as PyTorch's nn.LSTM has (`bias_ih`
         * and `bias_hh`): the bias is [2, 4 * units], and the two add up to the one bias it is
         * otherwise. Default false.
         */
        recurrentBias?: boolean;
    }

    /**
     * Long short-term memory: besides its output it keeps a memory cell, and learned gates
     * decide what of the cell to forget, what to add and what to output, so it remembers over
     * many steps. Its weights are Keras's, with the gates in Keras's order (input, forget,
     * candidate, output): kernel [features, 4 * units], recurrent kernel [units, 4 * units],
     * bias [4 * units] ([2, 4 * units] with `recurrentBias`). Its states are the output and the cell. Where its activations are
     * built-in ones of one op each (not leakyRelu or softmax, nor a function of one's own) and
     * its weights are of the sequence's dtype or a wider one (not float32 weights for a float64
     * sequence), its whole sequence is one op (ops.lstm); otherwise it is unrolled, as a
     * SimpleRNN.
     */
    export class LSTM extends Layer {
        constructor(options: LSTMOptions);
    }

    export interface GRUOptions extends RecurrentOptions {
        /** Of the gates. Default "sigmoid". */
        recurrentActivation?: activations.Activation;
        /**
         * true: the reset gate applies after the state's product, which has a bias of its own,
         * as in Keras by default and in PyTorch's GRU. Default true.
         */
        resetAfter?: boolean;
    }

    /**
     * A gated recurrent unit: an LSTM with fewer gates and no separate cell. Its weights are
     * Keras's, with the gates in Keras's order (update, reset, candidate): kernel
     * [features, 3 * units], recurrent kernel [units, 3 * units], and a bias of [2, 3 * units]
     * (the input's and the state's) with `resetAfter`, [3 * units] without. With `resetAfter`, a
     * bias, and activations and dtypes as an LSTM's that is one op, its whole sequence is one op
     * (ops.gru); otherwise it is unrolled, as a SimpleRNN.
     */
    export class GRU extends Layer {
        constructor(options: GRUOptions);
    }

    export interface BidirectionalOptions extends LayerOptions {
        /**
         * The recurrent layer that reads forwards (SimpleRNN, LSTM or GRU): a layer of its own,
         * created for this one. Its variables are named "<this layer>/forward_<that layer>/...".
         */
        layer: SimpleRNN | LSTM | GRU;
        /**
         * The one that reads backwards, with `goBackwards: true` and the same `returnSequences`,
         * `returnState` and `mask`, and the same `units` where `mergeMode` is "sum", "mul" or
         * "ave". Default: a copy of `layer` that reads backwards, with weights of its own, named
         * "<this layer>/backward_<layer>/...".
         */
        backwardLayer?: SimpleRNN | LSTM | GRU;
        /**
         * How the two outputs are joined: "concat" (on the last axis), "sum", "mul", "ave", or
         * null for both, as two outputs. Default "concat".
         */
        mergeMode?: "concat" | "sum" | "mul" | "ave" | null;
    }

    /**
     * Runs a recurrent layer forwards and a copy of it backwards over the same sequence, and
     * joins their outputs, so that each step's output knows the steps before it and after it.
     * With `returnSequences`, the backward layer's outputs are put back in the order of the
     * steps, and a masked step's outputs are zeros. With `returnState`, the forward layer's
     * states follow the output(s), then the backward layer's. Freezing it freezes both.
     */
    export class Bidirectional extends Layer {
        constructor(options: BidirectionalOptions);
    }

    export interface TimeDistributedOptions extends LayerOptions {
        /**
         * The layer to apply to every step: a layer of its own, created for this one (not
         * connected, not made by `share()`, not part of a model). Its variables are named after
         * this layer: "<this layer>/<that layer>/kernel".
         */
        layer: Layer;
    }

    /**
     * Applies a layer to every step of a sequence, with the same weights: [batch, steps, ...]
     * gives [batch, steps, ...] of the layer's result for each step, such as a Conv2D for every
     * frame of a video. Freezing it (`trainable: false`) freezes its layer too.
     */
    export class TimeDistributed extends Layer {
        constructor(options: TimeDistributedOptions);
    }

    export interface NestedOptions extends Omit<LayerOptions, "trainable" | "shape" | "dtype"> {
        /**
         * The model this layer computes, made by gw.model.create() or gw.model.import(). Its weights
         * are copied when the model that holds this layer is created; that model's training does
         * not change it.
         */
        model: model.Model;
        /**
         * The layers whose outputs this layer gives, by their names in the model as its summary()
         * lists them, in this order: the model cut after them. Default: the model's outputs (for
         * an import whose predict() gives probabilities, the scores its losses read).
         */
        outputs?: string[];
        /**
         * Which of the model's weights train: true (the default), false, or a function of a
         * weight's name in the model ("block4/conv/kernel") that returns true or false. It decides
         * for every weight the model trains, and those that freezing a layer froze (a frozen layer's,
         * a Nested layer's that `trainable` left out, or an ONNX file's that the import's `trainable`
         * left out), which a model's file notes, so that a model read back counts them too; running
         * averages, integers and quantized weights never train.
         */
        trainable?: boolean | ((name: string) => boolean);
        /**
         * Whether a training step runs the model's training pass (dropout, batch normalization on
         * the batch's statistics and its averages updated) or its inference pass (dropout off, the
         * averages used and kept). Default: false where `trainable` is false, else true.
         */
        training?: boolean;
    }

    /**
     * A model inside another: the passes of `model` as a layer, its weights the outer model's own,
     * named "<layer>/<name>" (the model's names, as its getWeights() gives them), and its layers'
     * names in summary() "<layer>/<name>". It takes one input per input of the model that its
     * outputs need, in the model's order, and gives one output per output (`layer.output(index)`
     * for the others). A model that generates cannot hold one yet.
     */
    export class Nested extends Layer {
        constructor(options: NestedOptions);
    }
}
