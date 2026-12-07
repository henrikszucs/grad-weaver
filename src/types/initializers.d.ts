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
    /**
     * Normal with standard deviation sqrt(2 / fanIn) (He et al. 2015), for layers with relu.
     * fanIn is the number of inputs of one output: every dimension of the kernel but the last.
     */
    export class HeNormal extends Initializer {}
    /**
     * Uniform between -limit and limit, limit = sqrt(6 / (fanIn + fanOut)) (Glorot & Bengio
     * 2010), for layers without relu: the default of MultiHeadAttention's projections, and of a
     * Dense layer in Keras. A kernel [inputs, outputs] has those fans; a convolution kernel
     * [height, width, in, out] has them times height * width.
     */
    export class GlorotUniform extends Initializer {}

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
}
