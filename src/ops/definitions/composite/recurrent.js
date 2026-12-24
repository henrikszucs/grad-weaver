// lstm and gru: a recurrent layer's whole sequence as one op, so that a GPU can run its time steps
// as a loop inside one dispatch, where the layer unrolled is a few dispatches a step (see
// docs/plans/done/2026-12-23-recurrent-layers-as-one-op.md). Each takes `projected`, the input's part of
// every gate with its bias for all the steps, [batch, steps, gates * units] (one product, made
// outside), the recurrent kernel [units, gates * units], a GRU's recurrent bias [gates * units],
// and a mask, [batch, steps] of bools or one bool for every step. Its result is the states after
// every step, [batch, steps, states * units], by step whichever way it reads: the output, then an
// LSTM's cell. Its decomposition is the layers' cells step after step (recurrent-cells.js), so that
// a backend without a kernel computes what the layer computed unrolled, bit for bit. Its gradient
// is an op of its own for what is sequential (recurrent-grad.js), and one product for the
// recurrent kernel's.

import { resolve as resolveActivation } from "../../../activations/index.js";
import { getDType } from "../../../core/dtype/index.js";
import { batchFactor, batchTimes, isBatch } from "../../../core/graph/batch.js";
import { formatShape, sameShape } from "../../../core/graph/shape.js";
import { defineOp } from "../../registry.js";
import { ACCUMULATE, requireAccumulate } from "../linalg.js";
import { inDType } from "../rules.js";
import { gruCell, gruInner, lstmCell, SEQUENCE_ACTIVATIONS, SEQUENCE_DTYPES, stepThrough } from "./recurrent-cells.js";

// Each cell's gates and states.
export const CELLS = Object.freeze({ "lstm": { "gates": 4, "states": 2 }, "gru": { "gates": 3, "states": 1 } });

const HALVES = ["float16", "bfloat16"];

/**
 * The attributes of the ops and of their gradients': `reverse` reads from the last step (a layer's
 * goBackwards); the activations, of the candidate and the output and of the gates, by name
 * (SEQUENCE_ACTIVATIONS); `productDType`, the dtype the state's products with the recurrent kernel
 * calculate in where it is not the values' own (a precision plan's 16-bit layer, as its other
 * products: src/precision/edit.js); and how their float sums add up (`accumulate`, as matmul's).
 */
export const SEQUENCE_ATTRS = Object.freeze({
    "reverse": { "type": "bool", "default": false },
    "activation": { "type": "string", "default": "tanh" },
    "recurrentActivation": { "type": "string", "default": "sigmoid" },
    "productDType": { "type": "dtype", "default": null },
    ...ACCUMULATE
});
export const SEQUENCE_ARGS = Object.freeze(Object.keys(SEQUENCE_ATTRS));

/**
 * Checks the inputs of `op` (of `cell`, "lstm" or "gru") of these shapes ({ projected, recurrent,
 * mask, bias }, a GRU's recurrent bias) and attributes: { batch, steps, units, width }.
 */
export function sequenceSizes(op, cell, { projected, recurrent, mask, bias = null }, attrs) {
    const { gates } = CELLS[cell];
    if (projected.length !== 3 || projected.slice(1).some(isBatch) || projected[1] < 1 || projected[2] < gates || projected[2] % gates !== 0) {
        throw new RangeError(`${op}: the input's part of the gates must be [batch, steps, ${gates} * units] of one step or more, but it is ${formatShape(projected)}.`);
    }
    const [batch, steps, width] = projected;
    const units = width / gates;
    if (!sameShape(recurrent, [units, width])) {
        throw new RangeError(`${op}: the recurrent kernel must be ${formatShape([units, width])} (units, ${gates} * units), but it is ${formatShape(recurrent)}.`);
    }
    if (mask.length !== 0 && !sameShape(mask, [batch, steps])) {
        throw new RangeError(`${op}: the mask must be ${formatShape([batch, steps])} (batch, steps) or one bool, but it is ${formatShape(mask)}.`);
    }
    if (bias !== null && !sameShape(bias, [width])) {
        throw new RangeError(`${op}: the recurrent bias must be ${formatShape([width])}, but it is ${formatShape(bias)}.`);
    }
    for (const name of ["activation", "recurrentActivation"]) {
        if (!SEQUENCE_ACTIVATIONS.includes(attrs[name])) {
            throw new TypeError(`${op}: "${name}" must be one of ${SEQUENCE_ACTIVATIONS.join(", ")}, not "${attrs[name]}".`);
        }
    }
    requireAccumulate(op, attrs);
    return { batch, steps, units, width };
}

/**
 * Checks the dtypes of `op`'s inputs ({ projected, recurrent, mask, bias, result }) and its
 * `productDType`, which is the values' own, or a 16-bit one where they are wider (a precision
 * plan's, whose values stay float32): their dtype.
 */
export function sequenceDType(op, { projected, recurrent, mask, bias = null, result = null }, { productDType }) {
    const dtype = getDType(projected).name;
    const others = [recurrent, bias, result].filter((each) => each !== null);
    if (!SEQUENCE_DTYPES.includes(dtype) || others.some((each) => getDType(each).name !== dtype)) {
        throw new TypeError(`${op} takes values of one dtype of ${SEQUENCE_DTYPES.join(", ")}, but got ${[projected, ...others].join(", ")}.`);
    }
    if (mask !== "bool") {
        throw new TypeError(`${op} takes a mask of bools, but it is ${mask}.`);
    }
    const products = productDType === null ? dtype : getDType(productDType).name;
    if (products !== dtype && (!HALVES.includes(products) || HALVES.includes(dtype))) {
        throw new TypeError(`${op}: the products calculate in the values' dtype, or in float16 or bfloat16 where the values are float32 or float64, not in ${products} where they are ${dtype}.`);
    }
    return dtype;
}

// The state's product with the recurrent kernel as the attributes have it: (state) => product.
function productWith(ops, recurrent, { productDType, accumulate }) {
    const kernel = productDType === null ? recurrent : inDType(ops, recurrent, productDType);
    return (state) => ops.matmul(productDType === null ? state : inDType(ops, state, productDType), kernel, accumulate);
}

/**
 * The result from the states after each step (stepThrough()): each step's states side by side,
 * then the steps one after another, both concats, so that where a step lowers the op a slice of a
 * step's state is that state (the program's simplification of a slice of a concat): the last
 * output alone copies no other. Of a mask of one bool, zeros where it is false, every step masked
 * (a select that the program's simplification takes away where it is the constant true).
 */
function joined(ops, after, mask) {
    const [batch, units] = after[0][0].shape;
    const steps = after.map((states) => {
        const parts = states.map((state) => ops.reshape(state, [batch, 1, units]));
        return parts.length === 1 ? parts[0] : ops.concat(parts, 2);
    });
    const result = steps.length === 1 ? steps[0] : ops.concat(steps, 1);
    return mask.shape.length === 0 ? ops.select(mask, result, ops.constant(0, [], result.dtype)) : result;
}

// The functions of the activations the attributes name.
const activationsOf = ({ activation, recurrentActivation }) => ({ "activation": resolveActivation(activation), "recurrentActivation": resolveActivation(recurrentActivation) });

/** lstm's decomposition: an LSTM's cell (lstmCell()) step after step. */
export function lstmSequence(ops, [projected, recurrent, mask], attrs) {
    const options = { "units": recurrent.shape[0], ...activationsOf(attrs), "product": productWith(ops, recurrent, attrs) };
    const cell = (part, states) => lstmCell(ops, part, states, options);
    return joined(ops, stepThrough(ops, projected, mask.shape.length === 0 ? null : mask, { "reverse": attrs.reverse, "count": 2, "units": options.units, cell }), mask);
}

/**
 * gru's decomposition: a GRU's cell of resetAfter (gruCell()) step after step, the state's part of
 * every gate at the first step the bias for every sample, so that `inners` (an array, or null)
 * gets each step's [batch, gates * units], for the gradient's decomposition.
 */
export function gruSequence(ops, [projected, recurrent, bias, mask], attrs, inners = null) {
    const [batch, , width] = projected.shape;
    const units = recurrent.shape[0];
    const product = productWith(ops, recurrent, attrs);
    // A constant of the values' dtype: an op's own arithmetic would make the number float32 next to bfloat16.
    const options = { units, ...activationsOf(attrs), "one": ops.constant(1, [], projected.dtype) };
    const cell = (part, [state], step) => {
        const inner = state === null ? ops.broadcastTo(bias, [batch, width]) : gruInner(ops, state, bias, product);
        if (inners !== null) {
            inners[step] = inner;
        }
        return gruCell(ops, part, state, inner, options);
    };
    return joined(ops, stepThrough(ops, projected, mask.shape.length === 0 ? null : mask, { "reverse": attrs.reverse, "count": 1, units, cell }), mask);
}

// x [batch, steps, n] as one matrix of all its rows, [batch * steps, n].
function rowsOf(ops, x) {
    const [batch, steps, n] = x.shape;
    return ops.reshape(x, [isBatch(batch) ? batchTimes(batchFactor(batch) * steps) : batch * steps, n]);
}

/**
 * The recurrent kernel's gradient, one product for all the steps: the output before each step but
 * the first read (which has none), [batch * (steps - 1), units], transposed, times the gradient of
 * that step's state part of the gates (`inner`, [batch, steps, gates * units]); null for one step.
 * Its operands as the state's products had them, and as a product's gradient takes them
 * (productGradient()): in a 16-bit dtype, the gradient rounded to it.
 */
export function recurrentGradient(ops, result, inner, { reverse, productDType, accumulate }, units) {
    const steps = result.shape[1];
    if (steps < 2) {
        return null;
    }
    const before = ops.slice(ops.slice(result, 2, 0, units), 1, reverse ? 1 : 0, steps - 1);
    const gates = ops.slice(inner, 1, reverse ? 0 : 1, steps - 1);
    const dtype = productDType ?? result.dtype;
    const states = inDType(ops, before, dtype);
    const gradient = HALVES.includes(getDType(dtype).name) ? inDType(ops, gates, dtype) : gates;
    return ops.matmul(ops.transpose(rowsOf(ops, states)), rowsOf(ops, gradient), accumulate);
}

/**
 * The inputs a kernel of the ops takes (kernelInputs): values of the result's dtype and the mask's
 * bools, at `maskAt` (by default every input would be of the result's dtype). A kernel's own limits
 * are its cost's.
 */
export const takesValues = (dtypes, output, maskAt) => dtypes.every((dtype, index) => (index === maskAt ? dtype === "bool" : dtype === output));

// The positional attributes of the gradient's op, from the op's.
const argsOf = (attrs) => SEQUENCE_ARGS.map((name) => attrs[name]);

defineOp({
    "name": "lstm",
    "inputs": ["projected", "recurrent", "mask"],
    "attrs": SEQUENCE_ATTRS,
    "args": SEQUENCE_ARGS,
    "shape": ([projected, recurrent, mask], attrs) => {
        const { batch, steps, units } = sequenceSizes("lstm", "lstm", { projected, recurrent, mask }, attrs);
        return [batch, steps, 2 * units];
    },
    "dtype": ([projected, recurrent, mask], attrs) => sequenceDType("lstm", { projected, recurrent, mask }, attrs),
    "kernelInputs": (dtypes, output) => takesValues(dtypes, output, 2),
    "decompose": lstmSequence,
    // The gradient of every gate's sum is the input's part's and the state's part's alike.
    "grad": (ops, [projected, recurrent, mask], [result], [gradient], attrs) => {
        const gates = ops.lstmGrad(projected, recurrent, mask, result, gradient, ...argsOf(attrs));
        return [gates, recurrentGradient(ops, result, gates, attrs, recurrent.shape[0]), null];
    }
});

defineOp({
    "name": "gru",
    "inputs": ["projected", "recurrent", "recurrentBias", "mask"],
    "attrs": SEQUENCE_ATTRS,
    "args": SEQUENCE_ARGS,
    "shape": ([projected, recurrent, bias, mask], attrs) => {
        const { batch, steps, units } = sequenceSizes("gru", "gru", { projected, recurrent, mask, bias }, attrs);
        return [batch, steps, units];
    },
    "dtype": ([projected, recurrent, bias, mask], attrs) => sequenceDType("gru", { projected, recurrent, mask, bias }, attrs),
    "kernelInputs": (dtypes, output) => takesValues(dtypes, output, 3),
    "decompose": gruSequence,
    // gruGrad gives the gradient of the input's part of every gate, then of the state's part,
    // which the reset gate scales: the recurrent kernel's and the recurrent bias's come from it.
    "grad": (ops, [projected, recurrent, bias, mask], [result], [gradient], attrs) => {
        const width = projected.shape[2];
        const both = ops.gruGrad(projected, recurrent, bias, mask, result, gradient, ...argsOf(attrs));
        const inner = ops.slice(both, 2, width, width);
        return [ops.slice(both, 2, 0, width), recurrentGradient(ops, result, inner, attrs, recurrent.shape[0]), ops.reduceSum(inner, [0, 1]), null];
    }
});
