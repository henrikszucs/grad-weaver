// The `initializers` namespace: the starting values of variables, drawn from seeded streams so
// that runs are repeatable.

import { Shape } from "./shared.js";

export namespace initializers {
    /** A built-in initializer refuses an option it does not have with a TypeError; a class of one's own takes any. */
    export interface InitializerOptions {
        /**
         * An integer from 0 to 4294967295. Default: 0. Each variable draws from its own stream
         * of the seed, so runs are repeatable and variables get unrelated numbers. The stream
         * is named after the variable: by the name of its layer if the layer was given one,
         * by the position of the layer in the model otherwise. The same model with the same
         * seeds therefore starts with the same weights, however many layers were created
         * before it.
         */
        seed?: number;
    }

    /** A seeded stream of random numbers; the same seed and variable give the same numbers. */
    export interface Random {
        /** An unsigned 32-bit integer. */
        uint32(): number;
        /** Uniform in the open interval (0, 1). */
        uniform(): number;
        /** Normally distributed with mean 0 and standard deviation 1. */
        normal(): number;
        /** An integer from 0 up to, but not including, `limit`. */
        below(limit: number): number;
        /** Shuffles an array in place and returns it. */
        shuffle<T>(items: T[]): T[];
    }

    export class Initializer {
        constructor(options?: InitializerOptions);
        readonly seed: number;
        /**
         * Custom initializers: return the starting values of a variable with this shape, one
         * number per element. Use `random`, not `Math.random()`, so that runs are repeatable.
         */
        protected initialize(shape: Shape, random: Random): ArrayLike<number>;
    }

    export class Zeros extends Initializer {}
    export class Ones extends Initializer {}

    export interface ConstantOptions extends InitializerOptions {
        /** Every starting value. Default 0. */
        value?: number;
    }

    /** Every value the same: `value`. */
    export class Constant extends Initializer {
        constructor(options?: ConstantOptions);
    }

    export interface NormalOptions extends InitializerOptions {
        /** Default 0. */
        mean?: number;
        /** The standard deviation, 0 or more. Default 0.05. */
        stddev?: number;
    }

    /** Normal with mean `mean` and standard deviation `stddev`. */
    export class RandomNormal extends Initializer {
        constructor(options?: NormalOptions);
    }

    /**
     * Normal with mean `mean` and standard deviation `stddev`, cut at two deviations from the
     * mean: a value beyond is drawn again (so the values' own deviation is about 0.88 · stddev).
     */
    export class TruncatedNormal extends Initializer {
        constructor(options?: NormalOptions);
    }

    export interface VarianceScalingOptions extends InitializerOptions {
        /** Above 0. Default 1. */
        scale?: number;
        /** Which count of the kernel divides the scale: its fan in, its fan out or their average. Default "fanIn". */
        mode?: "fanIn" | "fanOut" | "fanAvg";
        /**
         * Default "truncatedNormal": cut at two deviations, and widened so that its values keep
         * the variance; "untruncatedNormal"; "uniform", between ±sqrt(3 · scale / n).
         */
        distribution?: "truncatedNormal" | "untruncatedNormal" | "uniform";
    }

    /**
     * Values of variance scale / n (Keras's VarianceScaling), where n is the kernel's fan in (the
     * inputs that feed one output), its fan out or their average. As Keras's: a kernel [inputs,
     * outputs] has those fans; one of more dimensions, [..., inputs, outputs] (a convolution's
     * [height, width, in, out]), has them times the product of the others; one of one dimension
     * has it as both. The presets below take only `seed`.
     */
    export class VarianceScaling extends Initializer {
        constructor(options?: VarianceScalingOptions);
    }

    /**
     * Normal with standard deviation sqrt(2 / fanIn) (He et al. 2015), for layers with relu:
     * VarianceScaling with scale 2, "fanIn", "untruncatedNormal". Not truncated, unlike Keras's.
     */
    export class HeNormal extends Initializer {}
    /** Uniform between ±sqrt(6 / fanIn), for layers with relu: VarianceScaling with scale 2, "fanIn", "uniform". */
    export class HeUniform extends Initializer {}
    /**
     * Uniform between -limit and limit, limit = sqrt(6 / (fanIn + fanOut)) (Glorot & Bengio
     * 2010), for layers without relu: the default of MultiHeadAttention's projections, and of a
     * Dense layer in Keras. VarianceScaling with scale 1, "fanAvg", "uniform".
     */
    export class GlorotUniform extends Initializer {}
    /** Truncated normal with deviation sqrt(2 / (fanIn + fanOut)): VarianceScaling with scale 1, "fanAvg". */
    export class GlorotNormal extends Initializer {}
    /** Truncated normal with deviation sqrt(1 / fanIn) (LeCun 1998), for selu: VarianceScaling with scale 1, "fanIn". */
    export class LecunNormal extends Initializer {}
    /** Uniform between ±sqrt(3 / fanIn): VarianceScaling with scale 1, "fanIn", "uniform". */
    export class LecunUniform extends Initializer {}

    export interface RandomUniformOptions extends InitializerOptions {
        /** Default -0.05. */
        min?: number;
        /** Default 0.05. */
        max?: number;
    }

    /** Uniform between `min` and `max`: what an Embedding starts with. */
    export class RandomUniform extends Initializer {
        constructor(options?: RandomUniformOptions);
    }

    export interface OrthogonalOptions extends InitializerOptions {
        /** What the matrix is multiplied by. Default 1. */
        gain?: number;
    }

    /**
     * A matrix whose rows or columns are orthonormal, times `gain` (Saxe et al. 2014): what
     * the recurrent kernels of SimpleRNN, LSTM and GRU start with, as in Keras, so that a state
     * keeps its size from step to step. Every dimension but the last counts as rows, the last
     * as columns: the Q of the QR factorization of normally distributed numbers, transposed
     * where there are fewer rows than columns. Takes shapes of two dimensions or more.
     */
    export class Orthogonal extends Initializer {
        constructor(options?: OrthogonalOptions);
    }

    export interface IdentityOptions extends InitializerOptions {
        /** The diagonal's value. Default 1. */
        gain?: number;
    }

    /**
     * The identity matrix times `gain`: ones on the diagonal, also of a matrix that is not
     * square, zeros elsewhere. Takes shapes of exactly two dimensions.
     */
    export class Identity extends Initializer {
        constructor(options?: IdentityOptions);
    }
}
