// ops.gradients(target, sources) of a Computation's call()
// (docs/plans/done/2026-12-29-gradients-in-computations.md): the gradients of a scalar of a float
// dtype with respect to values of the call's graph, emitted into it by the autodiff that a model's
// training step uses (core/compiler/autodiff.js), so that the step computes them with the rest of
// the call, and the call can use them. Sources as an array give an array, zeros for a source that
// the target does not reach; as a record (name -> value, ops.weights()'s), a record, without the
// names of those. A weight's value stands for the weight (weights.js).

import { gradientDType, gradients } from "../../core/compiler/autodiff.js";
import { getDType } from "../../core/dtype/index.js";
import { SymbolicTensor } from "../../core/graph/graph.js";
import { formatShape } from "../../core/graph/shape.js";
import { describeArgument } from "./signature.js";
import { sourcesOf } from "./weights.js";

const isFloat = (value) => getDType(value.dtype).kind === "float";

/**
 * The op builder of a Computation's call(): `ops` (of `graph`), with gradients(); `record`, the
 * call's (record.js), knows the weights' values.
 */
export function withGradients(graph, ops, record = null) {
    return Object.freeze({ ...ops, "gradients": (target, sources) => gradientsOf(graph, ops, target, sources, record) });
}

/**
 * The gradients of `target` with respect to each of `sources`, values of `graph`, an array or a
 * record of them: per source a gradient of its shape, in the dtype autodiff keeps it in
 * (gradientDType(): the source's, or for a packed float the native float it widens to). Where the
 * target does not reach a source: zeros in an array, nothing in a record. Throws a TypeError for a
 * target that is not a scalar of a float dtype, for sources that are neither, and for a value of
 * an integer or bool dtype or of another graph.
 */
export function gradientsOf(graph, ops, target, sources, record = null) {
    if (!(target instanceof SymbolicTensor) || target.graph !== graph) {
        throw new TypeError(`ops.gradients(): the target is ${describeOf(target, graph)}, but it must be a value that this call made, a scalar of a float dtype (a loss).`);
    }
    if (target.shape.length !== 0 || !isFloat(target)) {
        throw new TypeError(`ops.gradients() takes the gradient of a scalar of a float dtype, such as a loss, but its target has shape ${formatShape(target.shape)} and dtype "${target.dtype}": ops.reduceSum() or ops.reduceMean() makes one of a value.`);
    }
    const isRecord = sources !== null && typeof sources === "object" && !Array.isArray(sources) && !(sources instanceof SymbolicTensor);
    if (!Array.isArray(sources) && !isRecord) {
        throw new TypeError("ops.gradients() takes its sources as an array, or a record of them by name: ops.gradients(loss, [w, b]), ops.gradients(loss, ops.weights(model)).");
    }
    const entries = isRecord ? Object.entries(sources) : sources.map((source, position) => [position, source]);
    for (const [key, source] of entries) {
        if (!(source instanceof SymbolicTensor) || source.graph !== graph) {
            throw new TypeError(`ops.gradients(): source ${label(key)} is ${describeOf(source, graph)}, but the sources must be values that this call made, or its inputs.`);
        }
        if (!isFloat(source)) {
            throw new TypeError(`ops.gradients(): source ${label(key)} has dtype "${source.dtype}", but gradients are taken with respect to values of a float dtype.`);
        }
    }
    // Each source's values, one autodiff for all, then each source's gradients added up in order.
    const groups = entries.map(([, source]) => sourcesOf(graph, record, target, source));
    const found = gradients(graph, ops, target, groups.flat());
    let at = 0;
    const summed = groups.map((group) => {
        let sum = null;
        for (let k = 0; k < group.length; k++) {
            const gradient = found[at++];
            if (gradient) {
                sum = sum ? ops.add(sum, gradient) : gradient;
            }
        }
        return sum;
    });
    if (isRecord) {
        return Object.fromEntries(entries.flatMap(([key], index) => (summed[index] === null ? [] : [[key, summed[index]]])));
    }
    return summed.map((gradient, position) => gradient ?? zerosLike(ops, sources[position]));
}

// A source's key, for a message: its position, or its name in a record.
const label = (key) => (typeof key === "number" ? String(key) : `"${key}"`);

// What a value given to ops.gradients() is, for a message.
function describeOf(value, graph) {
    return value instanceof SymbolicTensor && value.graph !== graph ? "a value of another graph" : describeArgument(value);
}

// Zeros of a value's shape, in the dtype of its gradient.
function zerosLike(ops, value) {
    return ops.broadcastTo(ops.constant(0, [], gradientDType(value)), [...value.shape]);
}
