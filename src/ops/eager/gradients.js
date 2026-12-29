// ops.gradients(target, sources) of a Computation's call()
// (docs/plans/done/2026-12-29-gradients-in-computations.md): the gradients of a scalar of a float
// dtype with respect to values of the call's graph, emitted into it by the autodiff that a model's
// training step uses (core/compiler/autodiff.js), so that the step computes them with the rest of
// the call, and the call can use them. Zeros for a source that the target does not reach.

import { gradientDType, gradients } from "../../core/compiler/autodiff.js";
import { getDType } from "../../core/dtype/index.js";
import { SymbolicTensor } from "../../core/graph/graph.js";
import { formatShape } from "../../core/graph/shape.js";
import { describeArgument } from "./signature.js";

const isFloat = (value) => getDType(value.dtype).kind === "float";

/** The op builder of a Computation's call(): `ops` (of `graph`), with gradients(). */
export function withGradients(graph, ops) {
    return Object.freeze({ ...ops, "gradients": (target, sources) => gradientsOf(graph, ops, target, sources) });
}

/**
 * The gradients of `target` with respect to each of `sources`, values of `graph`: an array of a
 * gradient per source, of its shape, in the dtype autodiff keeps it in (gradientDType(): the
 * source's, or for a packed float the native float it widens to), zeros where the target does not
 * reach the source. Throws a TypeError for a target that is not a scalar of a float dtype, for
 * sources that are not an array, and for a value of an integer or bool dtype or of another graph.
 */
export function gradientsOf(graph, ops, target, sources) {
    if (!(target instanceof SymbolicTensor) || target.graph !== graph) {
        throw new TypeError(`ops.gradients(): the target is ${describeOf(target, graph)}, but it must be a value that this call made, a scalar of a float dtype (a loss).`);
    }
    if (target.shape.length !== 0 || !isFloat(target)) {
        throw new TypeError(`ops.gradients() takes the gradient of a scalar of a float dtype, such as a loss, but its target has shape ${formatShape(target.shape)} and dtype "${target.dtype}": ops.reduceSum() or ops.reduceMean() makes one of a value.`);
    }
    if (!Array.isArray(sources)) {
        throw new TypeError("ops.gradients() takes its sources as an array: ops.gradients(loss, [w, b]).");
    }
    sources.forEach((source, position) => {
        if (!(source instanceof SymbolicTensor) || source.graph !== graph) {
            throw new TypeError(`ops.gradients(): source ${position} is ${describeOf(source, graph)}, but the sources must be values that this call made, or its inputs.`);
        }
        if (!isFloat(source)) {
            throw new TypeError(`ops.gradients(): source ${position} has dtype "${source.dtype}", but gradients are taken with respect to values of a float dtype.`);
        }
    });
    const found = gradients(graph, ops, target, sources);
    return found.map((gradient, position) => gradient ?? zerosLike(ops, sources[position]));
}

// What a value given to ops.gradients() is, for a message.
function describeOf(value, graph) {
    return value instanceof SymbolicTensor && value.graph !== graph ? "a value of another graph" : describeArgument(value);
}

// Zeros of a value's shape, in the dtype of its gradient.
function zerosLike(ops, value) {
    return ops.broadcastTo(ops.constant(0, [], gradientDType(value)), [...value.shape]);
}
