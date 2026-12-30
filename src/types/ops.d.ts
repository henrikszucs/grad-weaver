// The `ops` namespace: what layers, losses, metrics, activations and optimizers are written
// with: symbolic tensors, variables, and the op builder, which emits ops into the graph; and
// Computations, functions of the op builder run on tensors, and on models.

/// <reference lib="esnext.disposable" />

import { data } from "./data.js";
import { initializers } from "./initializers.js";
import { model } from "./model.js";
import { DType, DTypeLike, Shape, TypedArray } from "./shared.js";

export namespace ops {
    /**
     * Stands for the batch dimension in a symbolic shape. `reshape` can merge it with the
     * dimensions behind it ([batch, 4, 3] into [batch * 4, 3]), which gives a multiple of the
     * batch dimension: another symbol, shown as "batch*4" in messages, that `reshape` can split
     * again. Each sample keeps its elements together in it.
     */
    export const BATCH: unique symbol;

    /**
     * A dimension of a symbolic shape: a size, BATCH, or a multiple of BATCH (a symbol too; equal
     * multiples are the same symbol, so `===` compares dimensions).
     */
    export type Dimension = number | symbol;

    /** A value in the graph. It has a shape and a dtype, but no data. */
    export interface SymbolicTensor {
        readonly shape: Dimension[];
        readonly dtype: DType;
    }

    /** A named tensor that persists between steps: a weight or other state. */
    export interface Variable {
        readonly name: string;
        readonly shape: Shape;
        /**
         * The dtype it is used in: what `ops.read` gives in a layer, and what is saved. A
         * scaled weight's is a signed integer, "int8" or "int4": its reads give the values its
         * codes stand for, in `masterDType`, and a model file holds the codes and a scale per
         * channel of its last axis (see `fakeQuantize`).
         */
        readonly dtype: DType;
        /**
         * The dtype it is kept and trained in. For master weights (a trained variable of a
         * layer, in a float narrower than float32) "float32", or "float64" for a packed float
         * that float32 cannot hold; for a scaled weight a float; otherwise `dtype`.
         */
        readonly masterDType: DType;
        readonly trainable: boolean;
    }

    export interface VariableOptions {
        /** Default: zeros. */
        initializer?: initializers.Initializer;
        /**
         * Default: "float32" in a layer, "float64" in a metric (so that long sums stay
         * accurate). A trained variable of a layer in a narrower float (float16, fp8, a
         * codebook, ...) gets master weights: it is kept and updated in float32, and every
         * read in a layer rounds it to this dtype, so that small updates add up instead of
         * being rounded away. The gradient passes through that rounding unchanged.
         */
        dtype?: DTypeLike;
        /**
         * Default: true. Only float variables are trained: an integer or bool variable is
         * never trainable, and a metric's variables never are.
         */
        trainable?: boolean;
    }

    /** Where an optimizer declares its own state. */
    export interface VariableScope {
        addVariable(name: string, shape: Shape, options?: VariableOptions): Variable;
    }

    /**
     * A plain number becomes a constant. It takes the dtype of the tensor it is combined with
     * if that dtype holds the number exactly, so that `ops.add(bytes, 1)` stays "uint8".
     * Otherwise it is "float32", or "float64" if float32 cannot hold it (`1e39`, `2 ** 24 + 1`),
     * and the result is promoted: `ops.add(bytes, 300)` and `ops.mul(ints, 0.5)` give
     * "float32". Next to a packed float it is always one of those two, never the packed
     * dtype, which would round it (0.01 is 0 in "fp4_e2m1"); but next to "bfloat16", which has
     * float32's exponents, it is "bfloat16" where float32 holds it, as next to "float16"
     * (`ops.mul(y, 0.25)` stays "bfloat16"). An op's own decomposition and gradient keep it
     * float32 there, so that a built-in op calculates bfloat16 in float32.
     */
    export type Operand = SymbolicTensor | number;

    /**
     * The filters of resample and resize, along each axis:
     * - "nearest": the input position whose centre is nearest, as TensorFlow 2's and PyTorch's
     *   "nearest-exact"; a copy, without arithmetic
     * - "linear" ("bilinear"): a triangle, 2 taps
     * - "cubic" ("bicubic"): Keys's cubic convolution with a = −0.5 (as TensorFlow's and PIL's), 4 taps
     * - "lanczos3", "lanczos5": sinc windowed by sinc over 3 or 5 lobes, 6 or 10 taps
     * - "area": each input position weighted by how much of it the result position covers
     */
    export type ResampleMethod = "nearest" | "linear" | "bilinear" | "cubic" | "bicubic" | "lanczos3" | "lanczos5" | "area";

    /**
     * Emits ops into the graph. More ops are added as the op catalog grows, and an op of one's
     * own (`ops.define`) is a method of it too: `ops.<name>(...inputs, ...attributes)`. In
     * TypeScript, declare it by augmenting this interface:
     * `declare module "gradweaver" { namespace ops { interface OpBuilder { isru(x: SymbolicTensor): SymbolicTensor } } }`.
     *
     * Some ops are composite: defined by the simpler ops they are made of (their decomposition),
     * which is what they compute. A backend runs one with a kernel of its own where it has one
     * (faster, and keeping no values of the decomposition for the backward pass); elsewhere the
     * compiler runs the decomposition instead. Their kernels give the decomposition's results:
     * bit for bit on "js", within float32 precision on a GPU. They are softmax, logSoftmax,
     * sigmoid, variance, normalize, normalizeWith, normalizeGrad, reduceMaxGrad, indexMaxGrad, attention, attentionGrad,
     * attentionDropout, attentionDropoutGrad, lstm, gru, lstmGrad, gruGrad, dense, conv2dBias, matmulTransposed, einsum, dequantize,
     * quantizedMatmul, dequantizedMatmul, dequantizedDense and fakeQuantize; the comparisons less, lessEqual,
     * greaterEqual and notEqual, logicalXor, trunc, square, reciprocal, rsqrt and clip; the
     * activations softplus, softsign, elu, selu, hardSigmoid, hardSilu, mish, logSigmoid, gelu,
     * geluExact and silu; flip,
     * roll, pad, tile, repeat, stack, oneHot, classValue and reduceWidened;
     * reduceMin, argMin, logSumExp, reduceAny and reduceAll; sort, argTopK and topK; randomNormal; conv3d,
     * conv3dTranspose and conv3dKernelGradient; maxPool, maxPoolGrad and avgPool; and resize, spaceToDepth
     * and depthToSpace.
     */
    export interface OpBuilder {
        /**
         * A value fed in from outside when the graph runs, by its name; `shape` may hold BATCH.
         * `dtype` defaults to "float32". A model makes its own inputs (its Input layers and
         * targets): this is for graphs built by hand.
         */
        input(name: string, shape: Dimension[], dtype?: DTypeLike): SymbolicTensor;
        constant(value: number | number[] | TypedArray, shape?: Shape, dtype?: DTypeLike): SymbolicTensor;
        read(variable: Variable): SymbolicTensor;
        assign(variable: Variable, value: SymbolicTensor): void;
        /** Size of one dimension as a run-time scalar; the way to get the batch size. */
        dim(x: SymbolicTensor, axis: number): SymbolicTensor;
        /** Converts to another dtype. Casting to a narrow dtype quantizes. */
        cast(x: SymbolicTensor, dtype: DTypeLike): SymbolicTensor;
        /**
         * Same elements in the same order. One dimension may be -1, worked out from the others
         * as in NumPy. Each sample keeps its elements together: the dimensions in front of the
         * batch dimension keep their number of elements, and the batch dimension may take in
         * dimensions behind it, or give them back. Where x has a batch dimension and `shape`
         * names none, the -1 becomes it: [batch, 4, 3] to [-1, 3] gives [batch * 4, 3], and that
         * to [-1, 4, 3] gives [batch, 4, 3] again.
         */
        reshape(x: SymbolicTensor, shape: Dimension[]): SymbolicTensor;
        transpose(x: SymbolicTensor, axes?: number[]): SymbolicTensor;
        broadcastTo(x: SymbolicTensor, shape: Dimension[]): SymbolicTensor;
        /**
         * The matrix product, in one of three forms: two matrices, [rows, inner] times
         * [inner, columns]; a matrix applied to the last axis, [..., rows, inner] times
         * [inner, columns] (the leading dimensions are more rows, as for a Dense layer on a
         * sequence); or a batch of products, [..., rows, inner] times [..., inner, columns] with
         * the same leading dimensions on both (a product per sample and head, as in attention).
         * The batch dimension may be any dimension of a, and a leading dimension or the rows of
         * b, but not b's columns.
         */
        matmul(a: SymbolicTensor, b: SymbolicTensor, accumulate?: "float64" | "float32"): SymbolicTensor;
        /**
         * The matrix product of transposes of its inputs: matmul(transpose(a, axesA),
         * transpose(b, axesB)), where axes left out (or null) mean "as it is", not "reversed".
         * A kernel reads the inputs in place, without the copies that transpose makes. Composite;
         * the compiler puts it where a backend has a kernel for it, so a model need not use it.
         */
        matmulTransposed(a: SymbolicTensor, b: SymbolicTensor, axesA?: number[] | null, axesB?: number[] | null, accumulate?: "float64" | "float32"): SymbolicTensor;
        /**
         * What a Dense layer computes, as one op: activation(matmul(x, kernel) + bias), with a
         * kernel [inputs, units] applied to the last axis of x and a bias [units]. `activation`
         * is "linear" (the default) or "relu". Composite; the compiler puts it where a backend
         * has a kernel for it, so a layer need not use it.
         */
        dense(x: SymbolicTensor, kernel: SymbolicTensor, bias: SymbolicTensor, activation?: "linear" | "relu", accumulate?: "float64" | "float32"): SymbolicTensor;
        /**
         * The products and sums of one or two operands that an equation names, as torch.einsum
         * takes them: einsum("bhqd,bhkd->bhqk", query, key). Of two operands, a letter of both
         * and of the result is a batch, one of both alone is summed, and one of an operand and
         * the result is a row or a column; of one operand, a letter missing from the result is
         * summed. "..." stands for the axes the letters leave, aligned from the last; without
         * "->", the result is "..." and then the letters named once, in alphabetical order,
         * capitals first. Its products are one matmul after transposes, with matmul's sums and
         * dtype (reduceSum's of one operand). Refused by name: a letter twice in one operand (a
         * diagonal), a letter of one operand alone summed beside a second, sizes of a letter that
         * differ (PyTorch broadcasts a size of 1), and more than two operands. Composite.
         */
        einsum(equation: string, a: SymbolicTensor, b?: SymbolicTensor): SymbolicTensor;
        add(a: Operand, b: Operand): SymbolicTensor;
        sub(a: Operand, b: Operand): SymbolicTensor;
        mul(a: Operand, b: Operand): SymbolicTensor;
        div(a: Operand, b: Operand): SymbolicTensor;
        neg(x: SymbolicTensor): SymbolicTensor;
        abs(x: SymbolicTensor): SymbolicTensor;
        sqrt(x: SymbolicTensor): SymbolicTensor;
        exp(x: SymbolicTensor): SymbolicTensor;
        log(x: SymbolicTensor): SymbolicTensor;
        /**
         * The hyperbolic tangent, from -1 to 1. A float keeps its dtype; integers and bools give
         * "float32", as for exp. The gradient is calculated from the result: 1 - tanh(x)^2.
         */
        tanh(x: SymbolicTensor): SymbolicTensor;
        relu(x: SymbolicTensor): SymbolicTensor;
        greater(a: Operand, b: Operand): SymbolicTensor;
        /**
         * The larger of two values, element by element, as `Math.max` finds it: NaN if either is
         * NaN, and +0 rather than -0. The dtype is the one the two promote to (for bools it is
         * "or"). The gradient goes to the larger value; where the two tie, each gets half.
         */
        maximum(a: Operand, b: Operand): SymbolicTensor;
        /**
         * The smaller of two values, element by element, as `Math.min` finds it: NaN if either is
         * NaN, and -0 rather than +0. The dtype is the one the two promote to (for bools it is
         * "and"). The gradient goes to the smaller value; where the two tie, each gets half.
         */
        minimum(a: Operand, b: Operand): SymbolicTensor;
        select(condition: SymbolicTensor, a: Operand, b: Operand): SymbolicTensor;
        /**
         * x to the power y, as `Math.pow`: 1 where y is 0 (even for NaN), NaN for a negative x and
         * a y that is not whole. The dtype is a float: the one the two promote to, "float32" for
         * integers and bools. The gradient with respect to x is 0 where y is 0, and with respect
         * to y it is 0 where x is 0 and y is not negative (as in PyTorch).
         */
        pow(x: Operand, y: Operand): SymbolicTensor;
        /** The sine of x, in radians. A float keeps its dtype; integers and bools give "float32". */
        sin(x: SymbolicTensor): SymbolicTensor;
        /** The cosine of x, in radians. Dtypes as for sin. */
        cos(x: SymbolicTensor): SymbolicTensor;
        /**
         * The largest whole number not above x; -0 and NaN stay. An integer stays as it is (a bool
         * becomes "int32"). No gradient flows through floor, ceil, round, trunc or sign.
         */
        floor(x: SymbolicTensor): SymbolicTensor;
        /** The smallest whole number not below x. Dtypes as for floor. */
        ceil(x: SymbolicTensor): SymbolicTensor;
        /**
         * The nearest whole number, halfway cases to the even one (2.5 gives 2, as in NumPy and
         * PyTorch, not as `Math.round`); -0.4 gives -0. Dtypes as for floor.
         */
        round(x: SymbolicTensor): SymbolicTensor;
        /** Toward zero: ceil below 0, floor elsewhere. Dtypes as for floor. Composite. */
        trunc(x: SymbolicTensor): SymbolicTensor;
        /** -1, 0 or 1 as `Math.sign`: -0 and NaN stay. Dtypes as for floor. */
        sign(x: SymbolicTensor): SymbolicTensor;
        /**
         * The remainder of x / y with the sign of y (floored, as Python's % and PyTorch's
         * remainder): x - y * floor(x / y). Floats by 0 give NaN, integers by 0 give 0. The dtype
         * is the one the two promote to (bools as "int32").
         */
        mod(x: Operand, y: Operand): SymbolicTensor;
        /** The error function, from -1 to 1. Dtypes as for sin. */
        erf(x: SymbolicTensor): SymbolicTensor;
        /** log(1 + x), accurate where x is near 0. Dtypes as for sin. */
        log1p(x: SymbolicTensor): SymbolicTensor;
        /** exp(x) - 1, accurate where x is near 0. Dtypes as for sin. */
        expm1(x: SymbolicTensor): SymbolicTensor;
        /** x * x, in the dtype of x (a bool becomes "int32"). Composite. */
        square(x: SymbolicTensor): SymbolicTensor;
        /** 1 / x. Dtypes as for sin. Composite. */
        reciprocal(x: SymbolicTensor): SymbolicTensor;
        /** 1 / sqrt(x). Dtypes as for sin. Composite. */
        rsqrt(x: SymbolicTensor): SymbolicTensor;
        /**
         * x limited to [min, max]: minimum(maximum(x, min), max), so NaN stays NaN, and where min
         * is above max the result is max (as in NumPy and PyTorch). The dtype is the one the
         * three promote to. Composite.
         */
        clip(x: SymbolicTensor, min: Operand, max: Operand): SymbolicTensor;
        /**
         * a == b as numbers, for operands of any dtypes: a bool, false where either is NaN, true
         * for -0 and +0. No gradient flows through comparisons, logical ops, isNaN or isFinite.
         */
        equal(a: Operand, b: Operand): SymbolicTensor;
        /** a != b, true where either is NaN. Composite. */
        notEqual(a: Operand, b: Operand): SymbolicTensor;
        /** a < b, false where either is NaN. Composite. */
        less(a: Operand, b: Operand): SymbolicTensor;
        /** a <= b, false where either is NaN. Composite. */
        lessEqual(a: Operand, b: Operand): SymbolicTensor;
        /** a >= b, false where either is NaN. Composite. */
        greaterEqual(a: Operand, b: Operand): SymbolicTensor;
        /** True where both are; the inputs must be bools (compare or cast first). */
        logicalAnd(a: SymbolicTensor, b: SymbolicTensor): SymbolicTensor;
        /** True where either is; bools. */
        logicalOr(a: SymbolicTensor, b: SymbolicTensor): SymbolicTensor;
        /** True where exactly one is; bools. Composite. */
        logicalXor(a: SymbolicTensor, b: SymbolicTensor): SymbolicTensor;
        /** True where x is false; a bool. */
        logicalNot(x: SymbolicTensor): SymbolicTensor;
        /** True where x is NaN (never for an integer or a bool). */
        isNaN(x: SymbolicTensor): SymbolicTensor;
        /** True where x is neither NaN nor infinite (always for an integer or a bool). */
        isFinite(x: SymbolicTensor): SymbolicTensor;
        /**
         * The activation functions that are not ops of their own above, each calculated in floats:
         * a float keeps its dtype, integers and bools give "float32". All composite, and
         * differentiated through their decompositions. softplus is log(1 + exp(x)), which cannot
         * overflow; softsign x / (1 + |x|); elu x above 0 and alpha (exp(x) - 1) elsewhere
         * (`alpha` defaults to 1); selu the scaled elu of Klambauer et al. (2017); hardSigmoid
         * relu6(x + 3) / 6; hardSilu x hardSigmoid(x) (hard swish); mish x tanh(softplus(x));
         * logSigmoid log(sigmoid(x)), which cannot overflow; gelu GPT-2's tanh approximation
         * 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))) (PyTorch's gelu with approximate="tanh");
         * geluExact 0.5 x (1 + erf(x / sqrt(2))); silu x sigmoid(x) (swish). Their gradients work
         * the values between out again from x, so a training step keeps none of them.
         */
        softplus(x: SymbolicTensor): SymbolicTensor;
        softsign(x: SymbolicTensor): SymbolicTensor;
        elu(x: SymbolicTensor, alpha?: number): SymbolicTensor;
        selu(x: SymbolicTensor): SymbolicTensor;
        hardSigmoid(x: SymbolicTensor): SymbolicTensor;
        hardSilu(x: SymbolicTensor): SymbolicTensor;
        mish(x: SymbolicTensor): SymbolicTensor;
        logSigmoid(x: SymbolicTensor): SymbolicTensor;
        gelu(x: SymbolicTensor): SymbolicTensor;
        geluExact(x: SymbolicTensor): SymbolicTensor;
        silu(x: SymbolicTensor): SymbolicTensor;
        reduceSum(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        reduceMean(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /**
         * The largest element, as `Math.max` finds it: NaN if there is one, and +0 rather than
         * -0. The dtype stays (for bools it is "or"). The largest of nothing (an axis of size 0)
         * is -Infinity, an integer dtype's smallest number, or false. The gradient goes to the
         * largest elements; elements that tie share it.
         */
        reduceMax(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /**
         * The smallest element, as `Math.min` finds it: NaN if there is one, and -0 rather than
         * +0. The dtype stays (for bools it is "and"). The smallest of nothing is Infinity, an
         * integer dtype's largest number, or true. Composite: reduceMax of the values in reverse
         * order (negated floats; -1 - x for signed integers, the largest value - x for unsigned
         * ones, which stay in range), reversed again.
         */
        reduceMin(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /**
         * The index of the largest element along `axis` (default: the last), as int32: the first
         * of those that tie (-0 and +0 tie), and the first NaN if there is one. Of an axis of size
         * 0, 0. No gradient flows through it.
         */
        argMax(x: SymbolicTensor, axis?: number, keepDims?: boolean): SymbolicTensor;
        /** The index of the smallest element along `axis`, as argMax finds the largest. Composite. */
        argMin(x: SymbolicTensor, axis?: number, keepDims?: boolean): SymbolicTensor;
        /**
         * The order of the elements along `axis` (default: the last), as int32 positions: from the
         * smallest to the largest, or the other way with `descending`. PyTorch's `argsort` with
         * `stable=True`. The order is argMax's: NaN above every number, -0 and +0 equal, and of
         * elements that tie, the earlier first, in both directions, so it is the same on every
         * backend. The axis cannot be the batch dimension. No gradient flows through it.
         */
        argSort(x: SymbolicTensor, axis?: number, descending?: boolean): SymbolicTensor;
        /**
         * The elements along `axis` in argSort's order: takeAlong(x, argSort(x, axis, descending)).
         * PyTorch's `sort` with `stable=True`. Each element's gradient goes back to its place.
         * Composite.
         */
        sort(x: SymbolicTensor, axis?: number, descending?: boolean): SymbolicTensor;
        /**
         * The positions of the `k` largest elements along `axis` (default: the last), or of the k
         * smallest where `largest` is false, the best first, as int32: argSort's first k. PyTorch's
         * `topk` with `sorted=True`, whose indices this gives with ties by position. k runs from 0
         * to the axis's size. Composite.
         */
        argTopK(x: SymbolicTensor, k: number, axis?: number, largest?: boolean): SymbolicTensor;
        /**
         * The `k` largest elements along `axis` (or the k smallest), the best first: the values at
         * argTopK's positions. A model that takes both computes the order once. Composite.
         */
        topK(x: SymbolicTensor, k: number, axis?: number, largest?: boolean): SymbolicTensor;
        /**
         * log(sum(exp(x))) over the axes, without overflow: the largest value plus the log of the
         * sum of exp(x - largest). Of nothing, -Infinity. Its gradient is softmax. Integers and
         * bools give float32. Composite.
         */
        logSumExp(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /** Whether any element is true (not 0; NaN counts as true), as bool. Of nothing, false. Composite. */
        reduceAny(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /** Whether every element is true (not 0; NaN counts as true), as bool. Of nothing, true. Composite. */
        reduceAll(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /**
         * Running sums along `axis`: element j of a row is the sum of the row's elements up to j,
         * added as reduceSum adds them (32-bit integers wrap; bools count as int32). `exclusive`
         * leaves out element j itself, so the first is 0; `reverse` adds from the end of the row.
         * Its gradient is the running sum of the gradient, taken the other way.
         */
        cumulativeSum(x: SymbolicTensor, axis: number, exclusive?: boolean, reverse?: boolean): SymbolicTensor;
        /**
         * The gradient of reduceMax with respect to x, as one op: `y` is reduceMax(x, axes,
         * keepDims) and `g` its gradient, both of the reduced shape; the result has the shape of
         * x. The largest elements of each group share the group's gradient, the others get 0.
         * The dtype is g's if that is a float, "float32" for integers and bools. Composite.
         */
        reduceMaxGrad(x: SymbolicTensor, y: SymbolicTensor, g: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /**
         * The gradient of indexMax with respect to values, as one op: `y` is indexMax(values,
         * indices, axis, size) and `g` its gradient, both of y's shape; the result has the shape of
         * values. The values that are their slice's largest share its gradient (all of a slice's
         * values where its largest is NaN), the others get 0, and so does a value whose index names
         * no slice. The dtype is g's if that is a float, "float32" for integers and bools. Composite.
         */
        indexMaxGrad(values: SymbolicTensor, indices: SymbolicTensor, y: SymbolicTensor, g: SymbolicTensor, axis: number): SymbolicTensor;
        /** Passes the value through and blocks the gradient. */
        stopGradient(x: SymbolicTensor): SymbolicTensor;
        /**
         * A 2-D convolution of images [batch, height, width, channels] (channels last) with a
         * kernel [height, width, input channels / groups, output channels].
         * - `strides`: [down, across], default [1, 1].
         * - `padding`: "valid" (the default: the kernel stays inside the image, which shrinks)
         *   or "same" (zeros around the image, so that with strides of 1 the result keeps its
         *   size; an odd total padding puts the extra zero after the image, as in TensorFlow).
         * - `dilations`: [down, across], default [1, 1]: the step between two taps of the
         *   kernel, so that tap (i, j) reads the image i * down rows and j * across columns
         *   from the first. Strides and dilations may both be above 1, as in PyTorch.
         * - `groups`: default 1. The input channels and the output channels are split into this
         *   many runs, and each output channel sums over its own run of input channels only;
         *   as many groups as channels is a depthwise convolution.
         * - `pads`: [top, bottom, left, right], the zeros around the image, in place of what
         *   `padding` gives; null (the default) leaves it to `padding`.
         */
        conv2d(x: SymbolicTensor, kernel: SymbolicTensor, strides?: [number, number], padding?: "valid" | "same", dilations?: [number, number], groups?: number, pads?: [number, number, number, number] | null, accumulate?: "float64" | "float32"): SymbolicTensor;
        /**
         * What a Conv2D layer computes, as one op: activation(conv2d(x, kernel, ...) + bias),
         * with a bias of one value per output channel and conv2d's settings. `activation` is
         * "linear" (the default) or "relu". Composite; the compiler puts it where a backend has
         * a kernel for it, so a layer need not use it.
         */
        conv2dBias(x: SymbolicTensor, kernel: SymbolicTensor, bias: SymbolicTensor, strides?: [number, number], padding?: "valid" | "same", activation?: "linear" | "relu", dilations?: [number, number], groups?: number, pads?: [number, number, number, number] | null, accumulate?: "float64" | "float32"): SymbolicTensor;
        /**
         * The transpose of conv2d, which spreads each element back over the positions the kernel
         * covered: conv2d's gradient with respect to its input, and the op that makes images
         * larger in decoders. `size` is the [height, width] of the result, which has
         * kernel channels * groups channels; convolving the result with the same settings (as
         * conv2d's) gives the shape of `x`.
         */
        conv2dTranspose(x: SymbolicTensor, kernel: SymbolicTensor, size: [number, number], strides?: [number, number], padding?: "valid" | "same", dilations?: [number, number], groups?: number, pads?: [number, number, number, number] | null): SymbolicTensor;
        /**
         * conv2d's gradient with respect to a kernel of `size` [height, width], with conv2d's
         * settings: each kernel element is the sum, over the batch and every position, of the
         * image element it multiplied times `gradient` there. The result is [height, width,
         * x's channels / groups, gradient's channels].
         */
        conv2dKernelGradient(x: SymbolicTensor, gradient: SymbolicTensor, size: [number, number], strides?: [number, number], padding?: "valid" | "same", dilations?: [number, number], groups?: number, pads?: [number, number, number, number] | null): SymbolicTensor;
        /**
         * A 3-D convolution of volumes [batch, depth, height, width, channels] (channels last)
         * with a kernel [depth, height, width, input channels / groups, output channels]: conv2d's
         * settings along three axes, `strides` and `dilations` [depth, down, across] (default
         * [1, 1, 1]) and `pads` [front, back, top, bottom, left, right]. Composite: a conv2d per
         * depth tap of the kernel, of the depths that tap reads, and the taps' results added in
         * order, each rounded to the dtype before the next is added.
         */
        conv3d(x: SymbolicTensor, kernel: SymbolicTensor, strides?: [number, number, number], padding?: "valid" | "same", dilations?: [number, number, number], groups?: number, pads?: [number, number, number, number, number, number] | null): SymbolicTensor;
        /**
         * The transpose of conv3d, conv3d's gradient with respect to its input: `size` is the
         * [depth, height, width] of the result. Composite, a conv2dTranspose per depth tap.
         */
        conv3dTranspose(x: SymbolicTensor, kernel: SymbolicTensor, size: [number, number, number], strides?: [number, number, number], padding?: "valid" | "same", dilations?: [number, number, number], groups?: number, pads?: [number, number, number, number, number, number] | null): SymbolicTensor;
        /**
         * conv3d's gradient with respect to a kernel of `size` [depth, height, width]: [depth,
         * height, width, x's channels / groups, gradient's channels]. Composite, a
         * conv2dKernelGradient per depth tap.
         */
        conv3dKernelGradient(x: SymbolicTensor, gradient: SymbolicTensor, size: [number, number, number], strides?: [number, number, number], padding?: "valid" | "same", dilations?: [number, number, number], groups?: number, pads?: [number, number, number, number, number, number] | null): SymbolicTensor;
        /**
         * The largest value of each window of x [batch, ...sizes, channels] and channel, along
         * one, two or three spatial axes (a sequence, an image, a volume: as many as `window` has
         * sizes), as reduceMax finds it: NaN if the window holds one. The windows are `strides`
         * apart (default: the window, so that they tile). "valid" padding (the default) keeps
         * them inside x, leaving out a rest at the end; "same" places them as a convolution's
         * kernel, ceil(size / stride) along each axis, with the extra position of an odd padding
         * after x, and the padding holds the dtype's lowest value, so that it never counts.
         * `pads` (default null), [before, after] for each spatial axis, flat, place the windows
         * as PyTorch's padding does, in place of `padding` (which must then be "valid"); each
         * side smaller than the window. `ceilMode` (default false) keeps a last window that only
         * partly fits, where it starts inside x or its padding before, as PyTorch's ceil_mode.
         * Keeps the dtype. Composite: x's windows (slices and reshapes), then reduceMax, whose
         * gradient values that tie share.
         */
        maxPool(x: SymbolicTensor, window: number[], strides?: number[] | null, padding?: "valid" | "same", pads?: number[] | null, ceilMode?: boolean): SymbolicTensor;
        /**
         * The mean of each window and channel, with maxPool's windows, over the window's
         * positions inside x: the padding is not counted, as in TensorFlow and Keras.
         * `countPadding` (default false) counts the positions of `pads` too, as PyTorch's
         * count_include_pad, but not those past them that a last window of ceilMode reaches. A
         * float keeps its dtype, integers and bools give "float32". Composite: where every
         * window's count is the window's size, reduceMean of the windows; otherwise the windows'
         * sums in float32 (float64 for float64), divided by their counts, then rounded to the
         * result's dtype.
         */
        avgPool(x: SymbolicTensor, window: number[], strides?: number[] | null, padding?: "valid" | "same", pads?: number[] | null, ceilMode?: boolean, countPadding?: boolean): SymbolicTensor;
        /**
         * The gradient of maxPool with respect to x, as one op: `y` is maxPool(x, window,
         * strides, padding, pads, ceilMode) and `g` its gradient, both of the pooled shape; the result has the
         * shape of x. The elements of a window that nothing in it is above share the window's
         * gradient (ties and NaN share, and so does the padding where nothing inside is above it);
         * an element in several windows gets the sum of its shares. x must be a float; the dtype
         * is g's if that is a native float, the float it widens to if packed, "float32" for
         * integers and bools. Composite: maxPool's decomposition, differentiated.
         */
        maxPoolGrad(x: SymbolicTensor, y: SymbolicTensor, g: SymbolicTensor, window: number[], strides?: number[] | null, padding?: "valid" | "same", pads?: number[] | null, ceilMode?: boolean): SymbolicTensor;
        /**
         * x scaled along one axis to `size` positions, up or down, as TensorFlow 2's resize scales
         * an axis: result position i maps to (i + 0.5) · length / size − 0.5 (half-pixel centres),
         * and is a weighted sum of the input positions near it, as `method` weighs them (see
         * ResampleMethod). `antialias` (default true), when shrinking, widens linear, cubic and
         * Lanczos by the scale, so that every input position counts; nearest and area ignore it.
         * Taps outside x are left out and the others' weights scaled to sum to 1. The weights are
         * computed on the host in doubles and rounded to the result's dtype once, the same on every
         * backend; each element sums its taps in doubles from +0, in order, and is rounded once.
         * A NaN or an infinity reaches only the results whose taps cover it. A float keeps its
         * dtype, integers and bools give "float32"; nearest copies, keeping any dtype.
         * `transposed` (default false) is the gradient, the same table inverted: x is of the
         * result's length along the axis and `size` the input's, and each position gets the sum
         * of the values of the positions it fed, times their weights (transposed nearest counts:
         * bools give "int32"). Not along the batch dimension.
         */
        resample(x: SymbolicTensor, axis: number, size: number, method?: ResampleMethod, antialias?: boolean, transposed?: boolean): SymbolicTensor;
        /**
         * Sequences, images or volumes x [batch, ...axes, channels] (one to three spatial axes)
         * scaled to `size`, one size per axis, up or down: resample along each spatial axis in
         * turn, the first first, each rounded to the dtype before the next (an axis that keeps its
         * size is left as it is). As tf.image.resize, and Keras's Resizing. `method` defaults to
         * "linear", `antialias` to true. Composite.
         */
        resize(x: SymbolicTensor, size: number[], method?: ResampleMethod, antialias?: boolean): SymbolicTensor;
        /**
         * Each block of b x b pixels of images [batch, height, width, channels] as the channels of
         * one pixel: [batch, height / b, width / b, b · b · channels], in TensorFlow's order (the
         * block's rows, then its columns, then the channels). b divides the height and the width.
         * Keeps every value and the dtype. Composite: a reshape, a transpose and a reshape.
         */
        spaceToDepth(x: SymbolicTensor, blockSize: number): SymbolicTensor;
        /**
         * spaceToDepth undone: the channels of each pixel [batch, height, width, b · b · c] as a
         * block of b x b pixels, [batch, height · b, width · b, c]. Composite.
         */
        depthToSpace(x: SymbolicTensor, blockSize: number): SymbolicTensor;
        /**
         * Rows of `x` picked by integer indices: x is [rows, ...row], without the batch
         * dimension (a table, such as the vectors of an Embedding), and the result is
         * [...indices, ...row]. An index that names no row (negative, or not below the number of
         * rows) gives zeros: a GPU cannot report it, so no backend does. The gradient with
         * respect to x is scatterAdd.
         */
        gather(x: SymbolicTensor, indices: SymbolicTensor): SymbolicTensor;
        /**
         * A tensor of `rows` rows, each the sum of the rows of `values` whose index names it:
         * values is [...indices, ...row] and the result [rows, ...row]. An index that names no
         * row adds nothing. The gradient of gather, and the other way around.
         */
        scatterAdd(indices: SymbolicTensor, values: SymbolicTensor, rows: number): SymbolicTensor;
        /**
         * Joins tensors of one dtype along an axis. They must agree on every other dimension;
         * the batch dimension cannot be joined.
         */
        concat(values: SymbolicTensor[], axis: number): SymbolicTensor;
        /** `size` elements of an axis, from `start` on. Not along the batch dimension. */
        slice(x: SymbolicTensor, axis: number, start: number, size: number): SymbolicTensor;
        /**
         * x cut into parts along an axis (default 0; not the batch dimension): of the sizes in
         * `sizes`, which add up to the axis's size, or `sizes` parts of one size. Made of
         * slices, since an op has a fixed number of results.
         */
        split(x: SymbolicTensor, sizes: number | number[], axis?: number): SymbolicTensor[];
        /**
         * x with the slices along `axis` that `indices` (1-D integers) name, in their order: the
         * result has as many slices there as there are indices. One list serves every sample, so
         * the axis cannot be the batch dimension. An index that names no slice (negative, or not
         * below the axis's size) gives zeros, as in gather. The gradient with respect to x is
         * indexAdd.
         */
        indexSelect(x: SymbolicTensor, indices: SymbolicTensor, axis: number): SymbolicTensor;
        /**
         * `size` slices along `axis`, each the sum of the slices of `values` whose index names
         * it, added in the order of the indices; `values` has a slice there per index. An index
         * that names no slice adds nothing. The gradient of indexSelect, and the other way around.
         */
        indexAdd(values: SymbolicTensor, indices: SymbolicTensor, axis: number, size: number): SymbolicTensor;
        /**
         * `size` slices along `axis`, each element the largest of those of the slices of `values`
         * whose index names it: NaN where one of them is, +0 over -0, as reduceMax finds them. A
         * slice that no index names holds the dtype's smallest value (-Infinity, an integer's
         * smallest, false), and an index that names no slice adds nothing. The dtype is the
         * values'. PyTorch's `index_reduce_(axis, indices, values, "amax", include_self=False)`
         * on a tensor of the smallest value; a graph attention takes each node's largest score so.
         * The gradient goes to the values that are their slice's largest (indexMaxGrad).
         */
        indexMax(values: SymbolicTensor, indices: SymbolicTensor, axis: number, size: number): SymbolicTensor;
        /**
         * For every position of `indices` (integers, of x's shape but along `axis`), x's element
         * at its index along the axis: the result has the indices' shape. PyTorch's `gather`,
         * NumPy's `take_along_axis`, ONNX's GatherElements. The axis cannot be the batch
         * dimension. An index that names no position (negative, or not below the axis's size)
         * gives zeros. The gradient with respect to x is addAlong.
         */
        takeAlong(x: SymbolicTensor, indices: SymbolicTensor, axis: number): SymbolicTensor;
        /**
         * `size` positions along `axis`, each the sum of the values whose index names it, added in
         * the order of the indices along the axis; `indices` has the shape of `values`, and the
         * result theirs but `size` along the axis. PyTorch's `scatter_add_` into zeros, ONNX's
         * ScatterElements with the reduction "add". An index that names no position adds
         * nothing. The gradient of takeAlong, and the other way around.
         */
        addAlong(values: SymbolicTensor, indices: SymbolicTensor, axis: number, size: number): SymbolicTensor;
        /** The order of the elements reversed along each of `axes`. Composite. */
        flip(x: SymbolicTensor, axes: number[]): SymbolicTensor;
        /**
         * The elements moved `shift` places along an axis (back, for a negative shift), those
         * that pass the end coming in at the start, as torch.roll. Composite.
         */
        roll(x: SymbolicTensor, shift: number, axis: number): SymbolicTensor;
        /**
         * A border around x. `pads` holds [before, after] for each axis in order, [0, 0] for the
         * batch dimension: [batch, height, width, channels] with one pixel around each image is
         * [0, 0, 1, 1, 1, 1, 0, 0]. `mode` says what the border holds: "constant" (the default)
         * `value` (a finite number, default 0, as x's dtype holds it); "reflect" x mirrored at its edges without
         * repeating them (abc as cb abc ba); "replicate" the edge repeated; "circular" x from
         * its other end. A border wider than the axis goes on the same way. Composite.
         */
        pad(x: SymbolicTensor, pads: number[], mode?: "constant" | "reflect" | "replicate" | "circular", value?: number): SymbolicTensor;
        /**
         * x repeated as a whole along each axis, `reps[axis]` times (1 for the batch dimension):
         * abc to abcabc. Composite.
         */
        tile(x: SymbolicTensor, reps: number[]): SymbolicTensor;
        /** Each element repeated `repeats` times in a row along an axis: abc to aabbcc. Composite. */
        repeat(x: SymbolicTensor, repeats: number, axis: number): SymbolicTensor;
        /** Values of one shape and dtype joined along a new axis at `axis` (default 0). Composite. */
        stack(values: SymbolicTensor[], axis?: number): SymbolicTensor;
        /**
         * Class numbers as vectors: [...indices, depth], 1 at each index's class and 0 elsewhere,
         * in `dtype` (default "float32"). An index that names no class (negative, or not below
         * `depth`) gives zeros, as in TensorFlow. Composite.
         */
        oneHot(indices: SymbolicTensor, depth: number, dtype?: DTypeLike): SymbolicTensor;
        /**
         * The value of the class each target names: of `values` [..., classes] and `targets` [...]
         * (class numbers), [...], in the dtype reduceSum gives `values`. A target that names no
         * class (negative, or not below `classes`) gives 0, and so does -0 at the class: the
         * decomposition sets every other class to 0 and adds the row up. Its gradient is the
         * incoming one at the named class. Composite; a GPU reads the one value.
         */
        classValue(values: SymbolicTensor, targets: SymbolicTensor): SymbolicTensor;
        /**
         * reduceSum, reduceMean or variance (`reduction`) of x cast to the float `dtype`: the
         * reduction of cast(x, dtype). The compiler makes it of such a reduction where the cast
         * widens bfloat16 to float32, so that a GPU's kernel reads x in its 16 bits. Composite.
         */
        reduceWidened(x: SymbolicTensor, reduction: "sum" | "mean" | "variance", axes: number[] | null | undefined, keepDims: boolean | undefined, dtype: DTypeLike): SymbolicTensor;
        /**
         * Numbers uniform in [0, 1) as float32, of `shape` (which may hold BATCH): multiples of
         * 2^-24 from the counter-based generator Philox4x32-10. They are a pure function of the
         * seed (default 0), the stream (a name, default ""), the step and their position, so
         * every backend draws the same numbers. `step` is a uint32 scalar. A layer draws with
         * `context.randomUniform()`, which supplies the step and a stream of its own.
         */
        randomUniform(step: SymbolicTensor, shape: Dimension[], seed?: number, stream?: string): SymbolicTensor;
        /**
         * Normally distributed numbers (mean 0, standard deviation 1) as float32, of `shape`, by
         * Box–Muller from two draws of randomUniform with the same step and seed, from the
         * streams "<stream>/radius" and "<stream>/angle": sqrt(-2 log1p(-u)) · cos(2π v). Every
         * backend draws the same numbers. A layer draws with `context.randomNormal()`. Composite.
         */
        randomNormal(step: SymbolicTensor, shape: Dimension[], seed?: number, stream?: string): SymbolicTensor;
        /**
         * Probabilities along an axis (default: the last), which add up to 1: exp(x) divided by
         * the sum of exp(x). Composite; it subtracts the largest value first, so exp() cannot
         * overflow. A float keeps its dtype; integers and bools are calculated as "float32".
         */
        softmax(x: SymbolicTensor, axis?: number): SymbolicTensor;
        /**
         * The log of softmax, calculated without taking the log of 0. Composite. Dtypes as for
         * softmax.
         */
        logSoftmax(x: SymbolicTensor, axis?: number): SymbolicTensor;
        /**
         * 1 / (1 + exp(-x)), written so that it cannot overflow. Composite. A float keeps its
         * dtype; integers and bools are calculated as "float32".
         */
        sigmoid(x: SymbolicTensor): SymbolicTensor;
        /**
         * The mean of the squared distances from the mean over some axes (default: all):
         * calculated in two passes, which stays accurate. Composite.
         */
        variance(x: SymbolicTensor, axes?: number[], keepDims?: boolean): SymbolicTensor;
        /**
         * (x - mean) / sqrt(variance + epsilon), the statistics over `axes` (each group of the
         * other axes gets its own), then times `scale` plus `offset`, which broadcast to x. The
         * work of batch and layer normalization. x, scale and offset are float16, float32 or
         * float64, all of one dtype. `epsilon` defaults to 0.001. Composite; its gradient
         * keeps nothing of the size of x but x itself.
         */
        normalize(x: SymbolicTensor, scale: SymbolicTensor, offset: SymbolicTensor, axes: number[], epsilon?: number): SymbolicTensor;
        /**
         * normalize with x's statistics given: (x - mean) / sqrt(spread) * scale + offset, where
         * `mean` is the mean of x over `axes` and `spread` its variance plus epsilon, all
         * broadcast to x. What batch normalization does in training, which computes them anyway:
         * an element-wise op, which a GPU computes with the work after it. Given x's own
         * statistics, normalize's results bit for bit on the CPU; its gradient is normalize's, the
         * statistics' dependence on x included (`axes`), and none flows to them. Composite.
         */
        normalizeWith(x: SymbolicTensor, scale: SymbolicTensor, offset: SymbolicTensor, mean: SymbolicTensor, spread: SymbolicTensor, axes: number[]): SymbolicTensor;
        /**
         * The gradient of normalize with respect to x, given the gradient of its result and the
         * mean and variance of x over `axes` (broadcast to x). Composite.
         */
        normalizeGrad(x: SymbolicTensor, scale: SymbolicTensor, gradient: SymbolicTensor, mean: SymbolicTensor, variance: SymbolicTensor, axes: number[], epsilon?: number): SymbolicTensor;
        /**
         * Symmetric quantization: the integer codes of x, x / scale rounded to the nearest
         * integer (halfway cases to the even one) and saturated to `dtype`, an integer dtype
         * ("int8", "int4", ...). NaN gives 0. x and the scale are floats; the scale broadcasts
         * to x: one for all, or one per channel. The quotient is calculated as the dtype the
         * two promote to is (float32 for packed floats). No gradient flows through codes.
         */
        quantize(x: SymbolicTensor, scale: SymbolicTensor, dtype: DTypeLike): SymbolicTensor;
        /** codes times scale, in the scale's dtype: the values that the codes stand for. Composite. */
        dequantize(codes: SymbolicTensor, scale: SymbolicTensor): SymbolicTensor;
        /**
         * The values that x's integer codes stand for, with one scale per channel of x's last
         * axis: the largest magnitude over the other axes (NaN left out) over the largest code
         * (127 for "int8", 7 for "int4"), or 1 where that is not a positive finite number. That
         * is how `export(callback, { quantize })` makes codes, so on a CPU the values agree with
         * a quantized file's bit for bit. x is float16, float32 or float64, of two dimensions
         * or more, and `dtype` a signed integer dtype (of 16 bits at most for float16, which
         * holds no larger code). The gradient passes straight through, as
         * through a cast, so a model trains through the rounding: what a read of a scaled
         * weight gives. Composite.
         */
        fakeQuantize(x: SymbolicTensor, dtype: DTypeLike): SymbolicTensor;
        /**
         * The product of two quantized matrices, a [rows, inner] and b [inner, columns] of
         * integer codes: their products added up as int32 (exact, wrapping as int32 does), then
         * times aScale (one per row, [rows, 1], or one for all) and bScale (one per column, or
         * one for all), which are floats of one dtype, the result's. Composite.
         */
        quantizedMatmul(a: SymbolicTensor, aScale: SymbolicTensor, b: SymbolicTensor, bScale: SymbolicTensor): SymbolicTensor;
        /**
         * matmul(a, dequantize(codes, scale)): a product with a weight [inner, columns] of integer
         * codes and its scale (one for all, or one per column), whose kernel scales each code as
         * it loads it, so that the weight is never written out in floats. Composite; the compiler
         * puts it where a backend has a kernel for it, so a model need not use it.
         */
        dequantizedMatmul(a: SymbolicTensor, codes: SymbolicTensor, scale: SymbolicTensor, accumulate?: "float64" | "float32"): SymbolicTensor;
        /**
         * dense(x, dequantize(codes, scale), bias, activation): a Dense layer of a quantized
         * kernel, as one op (see dequantizedMatmul). Composite; the compiler puts it where a
         * backend has a kernel for it, so a model need not use it.
         */
        dequantizedDense(x: SymbolicTensor, codes: SymbolicTensor, scale: SymbolicTensor, bias: SymbolicTensor, activation?: "linear" | "relu", accumulate?: "float64" | "float32"): SymbolicTensor;
        /**
         * Attention, as in the Transformer: for every step of the query and every head, the
         * values of all positions weighed by softmax over the positions of query . key. query
         * is [batch, steps, heads, keyDim], key [batch, positions, heads, keyDim] and value
         * [batch, positions, heads, valueDim] (the layout a Dense projection reshaped gives); the
         * result is [batch, steps, heads, valueDim]. The scores are not scaled: scale the query
         * first. `mask` (bools that broadcast to [batch, heads, steps, positions]; default: all
         * true) hides the pairs where it is false, and `causal` lets step t see positions 0 to t
         * only. A hidden score becomes -1e9, so a step that may see no position weighs all alike.
         * Composite: where it pays (float32 or float64, heads of up to 32 numbers, or up to 64 on
         * long sequences), its kernels keep no weight of every pair, also for the gradient, which
         * computes them again; elsewhere it is its decomposition.
         */
        attention(query: SymbolicTensor, key: SymbolicTensor, value: SymbolicTensor, mask?: SymbolicTensor | null, causal?: boolean): SymbolicTensor;
        /**
         * The gradients of attention's query, key and value, as one op, which computes the
         * weights again: `output` is attention's result and `gradient` its gradient, both
         * [batch, steps, heads, valueDim], and `mask` a tensor of bools (not optional here). The
         * result is [batch, n]: each sample's gradients of the query, the key and the value,
         * flattened, one after the other, which attention's gradient rule cuts apart. Composite.
         */
        attentionGrad(query: SymbolicTensor, key: SymbolicTensor, value: SymbolicTensor, mask: SymbolicTensor, output: SymbolicTensor, gradient: SymbolicTensor, causal?: boolean): SymbolicTensor;
        /**
         * attention with dropout on its weights, as a training pass of the attention layers with
         * `dropout` makes it: a weight is dropped (0) where its number of a draw of randomUniform
         * of `step`, `seed` and `stream` (one number for each weight, of the shape [batch, heads,
         * steps, positions]) is below `rate`, from 0 up to, but not including, 1; the others are
         * multiplied by 1 / (1 - rate), as the Dropout layer does. `step` is a uint32 scalar, as
         * randomUniform's. Composite: where attention has kernels of its own, so has this one,
         * which draws the numbers it needs and keeps neither them nor the weights; elsewhere it is
         * its decomposition: the weights, the draw, and the weights kept times the values.
         */
        attentionDropout(query: SymbolicTensor, key: SymbolicTensor, value: SymbolicTensor, mask: SymbolicTensor | null, step: SymbolicTensor, causal: boolean, rate: number, seed?: number, stream?: string): SymbolicTensor;
        /**
         * The gradients of attentionDropout's query, key and value, as one op, which computes the
         * weights and draws the numbers again: as attentionGrad, with `step`, `rate`, `seed` and
         * `stream` as attentionDropout's. Composite.
         */
        attentionDropoutGrad(query: SymbolicTensor, key: SymbolicTensor, value: SymbolicTensor, mask: SymbolicTensor, step: SymbolicTensor, output: SymbolicTensor, gradient: SymbolicTensor, causal: boolean, rate: number, seed?: number, stream?: string): SymbolicTensor;
        /**
         * An LSTM layer's whole sequence, as one op, as Keras computes it: `projected` is the
         * input's part of the four gates (input, forget, candidate, output) with their bias, for
         * every step, [batch, steps, 4 * units] (the input times the kernel, plus the bias: one
         * product, made outside); `recurrent` the recurrent kernel, [units, 4 * units]; `mask`
         * [batch, steps] of bools, where a false step keeps the states before it (default: one
         * true, every step). The states start at zeros. The result is the output and the cell
         * after every step, side by side, [batch, steps, 2 * units], in the order of the steps
         * even where `reverse` reads them from the last (a layer's goBackwards). `activation`
         * (default "tanh") and `recurrentActivation`, of the gates (default "sigmoid"), name
         * activations of one op each. `productDType`: float16 or bfloat16, the dtype the state's
         * products calculate in where the values are float32 or float64, as a precision plan has
         * them (default: the values' own). Values of float16, bfloat16, float32 or float64.
         * Composite: its decomposition is the cells step after step, as the LSTM layer emitted
         * them before, so that a backend without a kernel computes what the layer did unrolled.
         * The LSTM layer emits it where its activations are such names.
         */
        lstm(projected: SymbolicTensor, recurrent: SymbolicTensor, mask?: SymbolicTensor | null, reverse?: boolean, activation?: SequenceActivation, recurrentActivation?: SequenceActivation, productDType?: DTypeLike | null, accumulate?: "float64" | "float32"): SymbolicTensor;
        /**
         * A GRU layer's whole sequence, as one op: as lstm, of Keras's GRU with resetAfter (its
         * default: the reset gate scales the state's product, which has a bias of its own).
         * `projected` is [batch, steps, 3 * units] (update, reset, candidate), `recurrent`
         * [units, 3 * units] and `recurrentBias` [3 * units]; the result is the output after
         * every step, [batch, steps, units]. The GRU layer emits it with resetAfter and a bias.
         * Composite.
         */
        gru(projected: SymbolicTensor, recurrent: SymbolicTensor, recurrentBias: SymbolicTensor, mask?: SymbolicTensor | null, reverse?: boolean, activation?: SequenceActivation, recurrentActivation?: SequenceActivation, productDType?: DTypeLike | null, accumulate?: "float64" | "float32"): SymbolicTensor;
        /**
         * The gradient of what is sequential in lstm, as one op, which computes the states again
         * and walks the steps back from the last: from lstm's inputs (`mask` not optional here),
         * its `result` and the result's `gradient`, the gradient of `projected`, which is every
         * gate's sum's, [batch, steps, 4 * units]; lstm's gradient rule makes the recurrent
         * kernel's of it, one product over all the steps. Of bfloat16 values in float32, as
         * autodiff keeps a packed dtype's gradient. Composite.
         */
        lstmGrad(projected: SymbolicTensor, recurrent: SymbolicTensor, mask: SymbolicTensor, result: SymbolicTensor, gradient: SymbolicTensor, reverse?: boolean, activation?: SequenceActivation, recurrentActivation?: SequenceActivation, productDType?: DTypeLike | null, accumulate?: "float64" | "float32"): SymbolicTensor;
        /**
         * The same of gru: the gradient of `projected`, then that of the state's part of every
         * gate (the state's product with the recurrent kernel, plus the recurrent bias), which
         * the reset gate scales, side by side, [batch, steps, 6 * units]. Composite.
         */
        gruGrad(projected: SymbolicTensor, recurrent: SymbolicTensor, recurrentBias: SymbolicTensor, mask: SymbolicTensor, result: SymbolicTensor, gradient: SymbolicTensor, reverse?: boolean, activation?: SequenceActivation, recurrentActivation?: SequenceActivation, productDType?: DTypeLike | null, accumulate?: "float64" | "float32"): SymbolicTensor;
    }

    /**
     * The activations of lstm and gru, by name: those of gw.activations that are one op each.
     */
    export type SequenceActivation = "linear" | "relu" | "sigmoid" | "tanh" | "gelu" | "geluExact" | "silu" | "elu" | "selu" | "softplus" | "softsign" | "hardSigmoid" | "hardSilu" | "mish" | "exp";

    /** The types an op's attribute can have. "number" is a finite one; "values" is a typed array; "shape" may hold BATCH. */
    export type AttributeType = "int" | "number" | "bool" | "string" | "dtype" | "ints" | "shape" | "values";

    export interface AttributeSpec {
        type: AttributeType;
        /** Without a default the attribute is required; a default of null means "optional, not set". */
        default?: unknown;
    }

    /** A value a reference kernel reads: concrete shape, and the values in the dtype's host array. */
    export interface KernelValue {
        /**
         * The values, in row-major order. A packed dtype's are in the array it calculates in
         * (float32 for narrow floats, float64 for packed integers), and the result is rounded to
         * it afterwards.
         */
        data: TypedArray;
        shape: number[];
        dtype: DType;
    }

    /**
     * An op of one's own, for `ops.define`. It is either composite, with `decompose`: made of
     * other ops, which is what it computes, and what every backend runs where no kernel of its own
     * runs it (`backend.registerKernel`); or primitive, with `reference`: computed by a kernel in
     * JavaScript, which is what it computes. The "js" and "wasm" backends run that kernel; a GPU
     * runs the op with a kernel registered for it, or on the host where `compile.fallback` names
     * a "js" resource. A saved model records the op's name and version, so loading it needs the
     * op defined first; export to PyTorch writes a composite op as its decomposition and refuses a
     * primitive one.
     */
    export interface OpDefinition {
        /** An identifier: the op builder's method, `ops.<name>`. Not a built-in op's name. */
        name: string;
        /** Default 1. Raise it where what the op computes changes; saved models record it. */
        version?: number;
        /** Names of the tensor inputs, in order. */
        inputs?: string[];
        /**
         * Names of the outputs (default one, "output"); with several, the builder returns an array.
         * Such an op is held as an op per output, named "<name>:<output>" (the name a kernel of
         * `backend.registerKernel` is registered for), each computing the whole op and giving its
         * output: a composite op's equal work is merged where a program uses several outputs; a
         * primitive op's kernel runs once for each output used.
         */
        outputs?: string[];
        attrs?: Record<string, AttributeSpec>;
        /** Attributes the builder takes as positional arguments after the inputs, in order. */
        args?: string[];
        /**
         * The output's shape from the inputs' shapes (an array of shapes for several outputs).
         * Shapes may hold BATCH, and multiples of it, which a rule may copy but not calculate with.
         */
        shape(inputShapes: Dimension[][], attrs: Record<string, any>): Dimension[] | Dimension[][];
        /** The output's dtype from the inputs' dtypes (an array for several outputs). */
        dtype(inputDTypes: DType[], attrs: Record<string, any>): DType | DType[];
        /**
         * The gradient of each input, emitted with ops (null where none flows), from the inputs,
         * the outputs and the gradients of the outputs. It may use nothing from inside the op. It
         * is called where a gradient reaches an output; with several outputs, the entry of one
         * that no gradient reaches is null. A composite op without it is differentiated through
         * its decomposition; a primitive op without it cannot be trained through.
         */
        grad?(ops: OpBuilder, inputs: SymbolicTensor[], outputs: SymbolicTensor[], outputGradients: SymbolicTensor[], attrs: Record<string, any>): (SymbolicTensor | null)[];
        /** A composite op: the ops it is made of; its output (an array of them for several). */
        decompose?(ops: OpBuilder, inputs: SymbolicTensor[], attrs: Record<string, any>): SymbolicTensor | SymbolicTensor[];
        /**
         * A primitive op: computes the output from the inputs, which it does not change. `output`
         * has the shape and dtype, and usually `data`, an array of the right type and length to
         * write into (its old contents are garbage); the kernel returns it, or another array,
         * which is copied. With several outputs, `output` is an array, one per output, of which
         * one has `data`, and the kernel returns an array of results, one per output.
         */
        reference?(inputs: KernelValue[], attrs: Record<string, any>, output: any): TypedArray | TypedArray[];
    }

    /**
     * Defines an op of one's own, which the op builder then has as a method (`ops.<name>`), for
     * layers, losses, metrics and activations. An op is defined once in a process; throws if the
     * definition is not valid, or the name is taken.
     */
    export function define(definition: OpDefinition): void;

    /**
     * What an eager op takes where the builder takes `T`: a tensor where it takes a symbolic
     * tensor, a tensor or a number where it takes an Operand, the rest as it is. Not distributed
     * over unions ([T]), so that an attribute's number stays a number.
     */
    export type EagerArgument<T> =
        [T] extends [SymbolicTensor] ? data.Tensor :
        [T] extends [SymbolicTensor[]] ? data.Tensor[] :
        [T] extends [number | undefined] ? T :
        [T] extends [Operand | undefined] ? data.Tensor | number | Exclude<T, Operand> :
        [T] extends [SymbolicTensor | null | undefined] ? data.Tensor | Exclude<T, SymbolicTensor> :
        T;

    /** A method of the op builder as an eager op: on tensors, resolving to tensors. */
    export type EagerOp<F> = F extends (...args: infer A) => infer R
        ? (...args: { [I in keyof A]: EagerArgument<A[I]> }) => Promise<R extends SymbolicTensor[] ? data.Tensor[] : data.Tensor>
        : never;

    /** The eager ops: every method of the op builder but the five that make a graph's own values. */
    export type EagerOps = { [K in Exclude<keyof OpBuilder, "input" | "constant" | "read" | "assign" | "dim">]: EagerOp<OpBuilder[K]> };

    /**
     * Every op of the op builder on tensors, with the builder's arguments: tensors where it takes
     * symbolic tensors, and numbers where it takes them. Each resolves to a tensor, or to an array
     * of them for an op that gives several (`split`): on the GPU resource that holds its tensors,
     * or on the host, run on the default CPU resource (the one a model gets when it names none).
     * Tensors on two places (the host and a GPU, or two GPUs) are refused. An op of one's own
     * (`define`) is an eager op too, from when it is defined. Each call is a step of one op,
     * compiled for its signature (its tensors' shapes and dtypes, its numbers' dtypes, its other
     * arguments, the resource) and kept: numbers that change from call to call compile nothing.
     * For a chain of ops in a loop, a Computation is one step for all of them.
     *
     * ```js
     * using a = new gw.data.Tensor([1, 2, 3, 4], [2, 2]);
     * using product = await gw.ops.eager.matmul(a, a);
     * using shifted = await gw.ops.eager.add(product, 1);
     * console.log(await shifted.data());   // Float32Array [8, 11, 16, 23]
     * ```
     */
    export const eager: EagerOps & {
        /**
         * Frees the steps that the eager ops keep: those of the last 256 signatures, holding at
         * most 64 MB between calls (the newest whatever it holds).
         */
        clear(): void;
    };

    /** The options of `ops.predict()` in a Computation's `call()`. */
    export interface ComputationPredictOptions {
        /**
         * Which weights the model calculates with, as `predict()`'s: "declared" (the default), each
         * in its dtype; "master", the masters of narrow weights, unrounded; "average", the running
         * averages of its optimizer's `ema`.
         */
        weights?: "declared" | "master" | "average";
        /**
         * The training pass, as `fit()` runs it, in place of the prediction pass: dropout on,
         * batch normalization on the batch's statistics, its moving statistics written when the
         * run ends (a second training pass of the model in the call reads what the first
         * assigned). Its random numbers are those of `fit()`'s batch at the model's count of
         * training steps; a further training pass in the call draws numbers of its own. With the
         * declared weights only. Default: false.
         */
        training?: boolean;
    }

    /** The options of `ops.loss()` in a Computation's `call()`. */
    export interface ComputationLossOptions {
        /**
         * One weight per sample, a value of the call of shape [batch] and dtype "float32", as
         * `fit()`'s sample weights: of a model created with `sampleWeights: true`. Default: 1 each.
         */
        sampleWeight?: SymbolicTensor;
    }

    /**
     * The op builder of a Computation's `call()`: every op of the builder, `gradients`, and with
     * the Computation's `models` `predict`, `weights`, `loss` and `update`.
     */
    export interface ComputationOps extends OpBuilder {
        /**
         * The gradients of `target`, a scalar of a float dtype that the call made (a loss), with
         * respect to each of `sources`: values of the call of a float dtype, its inputs or values
         * made from them (a number given to `run()` is an input of "float32"). Each gradient has
         * its source's shape and dtype (a packed float's, such as bfloat16's: the native float it
         * widens to), and is zeros where the target does not depend on its source. They are
         * values of the step like any other: the call may return them, or use them, to update
         * weights in the same step, or to take their gradients in turn (second derivatives).
         * Throws a TypeError for a target that is not a scalar of a float dtype, and for a source
         * of an integer or bool dtype. Only a Computation's builder has it: elsewhere (a layer, a
         * loss, an op's rules) a model's training step does the differentiating, and it throws.
         *
         * ```js
         * "call": (ops, w, x, y, rate) => {
         *     const loss = ops.reduceMean(ops.square(ops.sub(ops.matmul(x, w), y)));
         *     const [gradient] = ops.gradients(loss, [w]);
         *     return [loss, ops.sub(w, ops.mul(gradient, rate))];
         * }
         * ```
         */
        gradients(target: SymbolicTensor, sources: SymbolicTensor[]): SymbolicTensor[];
        /**
         * The same, of a record of sources by name, as `ops.weights()` gives a model's weights:
         * a record of the gradients of those that `target` depends on, by the same names (those it
         * does not depend on are left out). A weight's value stands for the weight: its gradient
         * is taken through every read of it in the call before `target`, every training pass's,
         * added up in their order, as `fit()` adds them.
         */
        gradients(target: SymbolicTensor, sources: Record<string, SymbolicTensor>): Record<string, SymbolicTensor>;
        /**
         * A model's prediction pass on values of the call: what `predict()` gives, its weights read
         * where the model keeps them, without a copy, as they are at each run. The model is one of
         * the Computation's `models`. One value, for a model whose outputs depend on one input,
         * gives the first output; an array of a value (or null, for an input that the outputs do
         * not depend on) per model input gives every output. Each value has the model input's shape
         * after a batch dimension, the same for all, and its dtype. The outputs are values of the
         * call like any other: `ops.gradients()` takes gradients through them, with respect to the
         * values given (a saliency map, an adversarial example). Throws a TypeError for a model that
         * the Computation does not name, and for values that are not the model's inputs. Only a
         * Computation's builder has it.
         *
         * ```js
         * using saliency = new gw.ops.Computation({
         *     "models": [classifier],
         *     "call": (ops, images, digit) => {
         *         const score = ops.reduceSum(ops.mul(ops.predict(classifier, images), digit));
         *         return ops.abs(ops.gradients(score, [images])[0]);
         *     }
         * });
         * ```
         */
        predict(model: model.Model, input: SymbolicTensor, options?: ComputationPredictOptions): SymbolicTensor;
        predict(model: model.Model, inputs: (SymbolicTensor | null)[], options?: ComputationPredictOptions): SymbolicTensor[];
        /**
         * The weights that a model's optimizer trains (`trainable`), as values of the call, by
         * `getWeights()`'s names and in its order: a weight kept with a float32 master gives its
         * master, which the optimizer reads. Each stands for its weight in `ops.gradients()`.
         * Only a Computation's builder has it, of one of its `models`.
         */
        weights(model: model.Model): Record<string, SymbolicTensor>;
        /**
         * `fit()`'s objective for the outputs of a training pass of the model in the call
         * (`ops.predict(model, inputs, { "training": true })`, every output, as its array form gives
         * them, or the one value of a model with one output), a float32 scalar: the model's losses
         * on `targets` (one per output that has a loss, of the shape and dtype that `fit()` takes
         * for it, an array or the one value), weighted as in `fit()`, plus what the layers of that
         * pass add (regularizers, `addLoss()`). A model without losses takes no targets and gives
         * what its layers add, 0 where they add nothing, so that a loss of one's own keeps them.
         * Throws a TypeError for outputs that are not a training pass's of that model, targets of
         * the wrong count, shape or dtype, and a model trained in phases. Only a Computation's
         * builder has it.
         */
        loss(model: model.Model, outputs: SymbolicTensor | SymbolicTensor[], targets?: SymbolicTensor | SymbolicTensor[], options?: ComputationLossOptions): SymbolicTensor;
        /**
         * Applies a model's own optimizer to the weights whose gradients are given (a record by
         * `getWeights()`'s names, as `ops.gradients(loss, ops.weights(model))` gives it; each of
         * its weight's shape, of a float dtype), as `fit()` does: its schedule, clipping, weight
         * decay, averages and master weights, its state the model's. The weights left out are not
         * written, nor their state. The weights and the state are written when the run ends: every
         * read of the call sees them as they were when it started. A run that updates a model is
         * one of its training steps: it counts, and moves its schedule and the random numbers of
         * its training passes; it takes its turn in the model's calls alone, as a batch of `fit()`
         * does. Throws a TypeError for a model without an optimizer, two updates of one model in a
         * call, a name that is not a trained weight, and, for now, a model trained in phases, an
         * optimizer with `accumulationSteps` above 1 or that scales its loss (`lossScale`), and a
         * model on several resources. Only a Computation's builder has it.
         *
         * ```js
         * using step = new gw.ops.Computation({
         *     "models": [model],
         *     "call": (ops, x, y) => {
         *         const loss = ops.loss(model, ops.predict(model, x, { "training": true }), y);
         *         ops.update(model, ops.gradients(loss, ops.weights(model)));
         *         return loss;
         *     }
         * });
         * ```
         */
        update(model: model.Model, gradients: Record<string, SymbolicTensor>): void;
    }

    /** The options of a Computation. */
    export interface ComputationOptions<R extends SymbolicTensor | SymbolicTensor[] = SymbolicTensor | SymbolicTensor[]> {
        /**
         * The computation, written with the op builder as a layer's `call()` is: given a symbolic
         * tensor for each input of `run()` (a number given there is a scalar of "float32"), it
         * returns a value, or an array of values (empty where it updates a model). It has no inputs
         * (`ops.input()`) and no variables (`ops.read()`, `ops.assign()`) of its own. Its builder
         * also takes gradients (`ops.gradients()`), runs the Computation's `models`
         * (`ops.predict()`) and trains them (`ops.weights()`, `ops.loss()`, `ops.update()`).
         */
        call(ops: ComputationOps, ...inputs: SymbolicTensor[]): R;
        /**
         * Where it runs: the id of a resource of this instance, not another instance's
         * ("remote"). Tensors on the host are moved there, and its results stay there; tensors on
         * another GPU resource are refused. Default: where its tensors are, or the default CPU
         * resource for tensors on the host (the one a model gets when it names none).
         */
        resource?: string;
        /**
         * As `compile.fallback`: "error" (default), where a step with an op that the resource has no
         * kernel for is refused, or "resource:<id>", the resource that runs those ops. With
         * `models`, the default is the first model's `compile.fallback` that names a resource.
         */
        fallback?: "error" | `resource:${string}`;
        /**
         * The models that `call()` runs, with `ops.predict()`, and trains, with `ops.update()`.
         * The Computation then runs where their weights are: each model's primary resource, one
         * for all of them (a `resource` named must be it; tensors on the host are moved there). A
         * run takes its turn in each model's calls, as `predict()` does: after a `fit()` made
         * before it, and at once from a callback of `fit()`; one that updates a model, alone, as a
         * batch of `fit()` does. A model in sections, or whose primary is another instance's, is
         * refused. A model disposed lets go of the steps that run it, and the Computation runs no
         * more.
         */
        models?: model.Model[];
        /**
         * The most steps it keeps, one per signature (the inputs' shapes and dtypes, and the
         * resource); the oldest is let go past it. Default: 16.
         */
        signatures?: number;
    }

    /**
     * A function of the op builder, compiled for each signature that it runs with and kept, then
     * run on tensors where they are: on the GPU resource that holds them, its results staying
     * there, or on the CPU. Its ops are one step, fused as a model's are, with no tensors made
     * between them. For loops on tensors: a sampler's step, a schedule's arithmetic, a metric of
     * one's own, and with `ops.gradients()` a training loop of one's own; with `models`, trained
     * models in the step too (`ops.predict()`), gradients through them, and a training loop of
     * one's own over them (`ops.update()`), with the model's own optimizer. Free it with
     * `dispose()` or `using`.
     *
     * ```js
     * using scaled = new gw.ops.Computation({ "call": (ops, x, s) => ops.mul(ops.sub(x, 0.5), s) });
     * using y = await scaled.run([x, 2]);
     * ```
     */
    export class Computation<R extends SymbolicTensor | SymbolicTensor[] = SymbolicTensor | SymbolicTensor[]> {
        constructor(options: ComputationOptions<R>);
        /**
         * Runs the computation on `inputs`: tensors, on one place, and numbers (scalars of
         * "float32"; a tensor of shape [] gives another dtype). Resolves to what `call` gives, as
         * tensors. A new signature compiles a step, kept for the next run of it; numbers that
         * change from run to run compile nothing. Rejects where its tensors are on two places (the
         * host and a GPU, or two GPUs), or where `call` cannot be built for the inputs (the error
         * the op builder gives, or a CompileError); with `models`, where its tensors are on a GPU
         * other than the models', or a model was disposed.
         */
        run(inputs: (data.Tensor | number)[]): Promise<R extends SymbolicTensor[] ? data.Tensor[] : data.Tensor>;
        /** Frees the steps it keeps. Safe to call more than once. */
        dispose(): void;
        [Symbol.dispose](): void;
    }
}
