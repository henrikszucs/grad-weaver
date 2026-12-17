// Reductions made of reduceMax and argMax (ops/definitions/reduce.js): reduceMin and argMin, of
// the values in reverse order; logSumExp; reduceAny and reduceAll, of bools; and reduceWidened, a
// reduction of a value cast to a wider float, which a rewrite makes for the GPUs.

import { getDType, integerRange } from "../../../core/dtype/index.js";
import { defineOp } from "../../registry.js";
import { ARGMAX_ATTRS, REDUCTION_ATTRS, reducedShape } from "../reduce.js";
import { asReal, inDType, keepReduced, realOf } from "../rules.js";

/**
 * x's values in reverse order, exactly, which reversing again gives back: a float negated (NaN
 * stays NaN; -0 and +0 swap), a signed integer subtracted from -1 and an unsigned one from its
 * largest value (neither leaves the dtype's range, where negating the smallest int32 would), a
 * bool negated. A codebook need not hold its levels negated, so it is reversed as float32.
 */
function reversed(ops, x) {
    const dtype = getDType(x.dtype);
    if (dtype.kind === "bool") {
        return ops.logicalNot(x);
    }
    if (dtype.kind === "float") {
        return ops.neg(dtype.levels ? ops.cast(x, "float32") : x);
    }
    return ops.sub(ops.constant(dtype.signed ? -1 : integerRange(x.dtype).largest, [], x.dtype), x);
}

// x's values as bools: a number is true where it is not 0, NaN included.
const truths = (ops, x) => inDType(ops, x, "bool");

/**
 * The smallest element, as Math.min finds it: NaN if there is one, and -0 rather than +0. The
 * smallest of nothing is the largest value (Infinity, an integer dtype's largest, or true).
 */
defineOp({
    "name": "reduceMin",
    "inputs": ["x"],
    "attrs": REDUCTION_ATTRS,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": ([x]) => x,
    "decompose": (ops, [x], { axes, keepDims }) => {
        const smallest = reversed(ops, ops.reduceMax(reversed(ops, x), axes, keepDims));
        return inDType(ops, smallest, x.dtype);
    }
});

// The index of the smallest element along an axis, as int32: the first of those that tie, and
// the first NaN if there is one. Of an axis of size 0, 0.
defineOp({
    "name": "argMin",
    "inputs": ["x"],
    "attrs": ARGMAX_ATTRS,
    "args": ["axis", "keepDims"],
    "shape": ([x], { axis, keepDims }) => reducedShape([x], { "axes": [axis], keepDims }),
    "dtype": () => "int32",
    "decompose": (ops, [x], { axis, keepDims }) => ops.argMax(reversed(ops, x), axis, keepDims),
    "grad": () => [null]
});

/**
 * log(sum(exp(x))) over the axes, without overflow: the largest value m plus the log of the sum
 * of exp(x - m), m taken as 0 where it is infinite (so that -Infinity - -Infinity makes no NaN),
 * as PyTorch does. Its gradient is softmax: no gradient flows through m, which cancels out. Of
 * nothing, -Infinity. Integers and bools are calculated as float32.
 */
defineOp({
    "name": "logSumExp",
    "inputs": ["x"],
    "attrs": REDUCTION_ATTRS,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": realOf,
    "decompose": (ops, [x], { axes, keepDims }) => {
        const values = asReal(ops, x);
        const largest = ops.reduceMax(values, axes, true);
        const shift = ops.stopGradient(ops.select(ops.isFinite(largest), largest, ops.constant(0, [], values.dtype)));
        const total = ops.add(ops.log(ops.reduceSum(ops.exp(ops.sub(values, shift)), axes, true)), shift);
        return keepDims ? total : ops.reshape(total, reducedShape([x.shape], { axes, keepDims }));
    },
    // g * exp(x - y), softmax's weights, worked out again from x and the result: through the
    // decomposition, the backward pass would keep its exp(x - shift), a value of the size of x
    // (as GPT-2's loss has it, 823 MB).
    "grad": (ops, [x], [y], [g], attrs) => {
        const keep = (value) => keepReduced(ops, value, x, attrs);
        return [ops.mul(keep(g), ops.exp(ops.sub(asReal(ops, x), keep(y))))];
    }
});

// Whether any element is true (not 0), as bool: reduceMax of bools. Of nothing, false.
defineOp({
    "name": "reduceAny",
    "inputs": ["x"],
    "attrs": REDUCTION_ATTRS,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": () => "bool",
    "decompose": (ops, [x], { axes, keepDims }) => ops.reduceMax(truths(ops, x), axes, keepDims)
});

// Whether every element is true (not 0), as bool: no element is false. Of nothing, true.
defineOp({
    "name": "reduceAll",
    "inputs": ["x"],
    "attrs": REDUCTION_ATTRS,
    "args": ["axes", "keepDims"],
    "shape": reducedShape,
    "dtype": () => "bool",
    "decompose": (ops, [x], { axes, keepDims }) => ops.logicalNot(ops.reduceMax(ops.logicalNot(truths(ops, x)), axes, keepDims))
});

// The reductions that reduceWidened takes, by its `reduction`.
const WIDENED = { "sum": "reduceSum", "mean": "reduceMean", "variance": "variance" };

/**
 * reduceSum, reduceMean or variance (`reduction`: "sum", "mean", "variance") of x widened to the
 * float `dtype`: the reduction of cast(x, dtype). Not for models to write: the rewrite
 * "reduce-widened" (ops/rewrites.js) makes it of such a reduction where the cast widens bfloat16
 * to float32 exactly, so that a GPU's kernel reads x in its 16 bits and widens each value as it
 * reads it, where the float32 copy was written out for the reduction to read (a batch
 * normalization's statistics of a bfloat16 model: 1.4 ms of ResNet-50's step in copies).
 */
defineOp({
    "name": "reduceWidened",
    "inputs": ["x"],
    "attrs": { ...REDUCTION_ATTRS, "reduction": { "type": "string" }, "dtype": { "type": "dtype" } },
    "args": ["reduction", "axes", "keepDims", "dtype"],
    "shape": ([x], attrs) => {
        if (!Object.hasOwn(WIDENED, attrs.reduction)) {
            throw new TypeError(`reduceWidened takes a reduction of "sum", "mean" or "variance", not "${attrs.reduction}".`);
        }
        return reducedShape([x], attrs);
    },
    "dtype": (_, { dtype }) => {
        if (getDType(dtype).kind !== "float") {
            throw new TypeError(`reduceWidened widens to a float, not ${dtype}.`);
        }
        return dtype;
    },
    // Its kernels read bfloat16 and sum in float32.
    "kernelInputs": ([x], output) => x === "bfloat16" && output === "float32",
    "decompose": (ops, [x], { reduction, axes, keepDims, dtype }) => ops[WIDENED[reduction]](ops.cast(x, dtype), axes, keepDims)
});
