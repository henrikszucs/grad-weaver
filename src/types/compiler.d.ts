// The `compiler` namespace: hooks into how a model's steps are compiled for a backend.

import { ops } from "./ops.js";
import { DType } from "./shared.js";

export namespace compiler {
    /** One op of a step's compiled program. */
    export interface Instruction {
        readonly op: string;
        readonly attrs: Readonly<Record<string, any>>;
        /** The values it takes: indices into the program's values. */
        readonly inputs: readonly number[];
        /** The value it computes. */
        readonly output: number;
        /**
         * Where it was emitted: the names of the layers, or "loss:<name>", "metric:<name>",
         * "optimizer". Empty for ops of the model itself.
         */
        readonly scopes: readonly string[];
    }

    /** A value of the program, with its concrete-or-symbolic shape (BATCH stays a symbol). */
    export interface ProgramValue {
        readonly kind: "input" | "variable" | "constant" | "computed";
        readonly shape: readonly ops.Dimension[];
        readonly dtype: DType;
    }

    /** What a rule sees of the program it is tried on. */
    export interface ProgramView {
        readonly values: readonly ProgramValue[];
        /** The instruction that computes a value, or undefined (an input, variable or constant). */
        producer(value: number): Instruction | undefined;
        /** How many instructions use a value, plus one for each fetch and assignment of it. */
        uses(value: number): number;
    }

    /** A pattern a rule found, ending at the instruction it was tried on. */
    export interface RewriteMatch {
        /** The instructions the replacement takes the place of, the matched one last. */
        nodes: Instruction[];
        /** The values the replacement takes, in the order of its op's inputs. */
        inputs: number[];
        /** The replacement's attributes. */
        attrs: Record<string, unknown>;
    }

    /**
     * A rule that puts one composite op in place of a pattern of ops: where the backend runs the
     * replacement with a kernel of its own, so that a faster kernel takes over several ops. The
     * replacement's decomposition is the pattern, so a rule changes how a step is computed, never
     * what. Rules apply to the compiled program of each backend, after autodiff (saved models
     * never hold their replacements), are tried by priority (highest first), then by name, and
     * `compile.rewrites: false` turns them off. A match is refused where a value inside the
     * pattern is used outside it, where the backend cannot run the replacement, and where an op of
     * the pattern has a kernel forced with `compile.kernels`; a replacement whose shape or dtype
     * differs from the pattern's fails to compile. So in a training step, a pattern whose inner
     * values the backward pass reads (div's gradient reads its divisor) stays as it is; one whose
     * inner values only feed its next op (a product's, then a sum's) is replaced there too.
     */
    export interface RewriteRule {
        /** Unique. */
        name: string;
        /** Default 1. Raise it when the rule changes. */
        version?: number;
        /** The composite op (built-in, or defined with `ops.define`) that replaces the pattern. */
        replacement: string;
        /** Default 0. A rule for a larger pattern can go before one for a part of it. */
        priority?: number;
        /** The pattern ending at `instruction`, or null. */
        match(instruction: Instruction, view: ProgramView): RewriteMatch | null;
    }

    /** Registers a rewrite rule for every model compiled afterwards. Throws if it is not valid. */
    export function registerRewrite(rule: RewriteRule): void;
}
