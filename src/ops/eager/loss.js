// ops.loss(model, outputs, targets, options) of a Computation's call()
// (docs/plans/done/2026-12-30-training-loops-over-models.md): fit()'s objective for the outputs of a
// training pass of the model in the call (predict.js): the model's losses, their nodes copied from
// its graph (core/graph/copy.js) onto the pass's outputs and the targets given, weighted as fit() weighs them,
// plus what the layers of that pass added (regularizers, addLoss()), by fit()'s very ops
// (model/computation-training.js), so that a loop that minimises it trains as fit() does.

import { copyNodes } from "../../core/graph/copy.js";
import { SymbolicTensor } from "../../core/graph/graph.js";
import { formatShape } from "../../core/graph/shape.js";
import { requireOptions } from "../../core/options.js";
import { cachedRead, placeOf } from "./record.js";
import { describeArgument } from "./signature.js";

/** ops.loss() of a call: `sides`, the Computation's models; `record`, the call's (record.js). */
export function lossOf(graph, ops, sides, record, model, outputs, targets, options = {}) {
    const place = placeOf(sides, model, "ops.loss()");
    const side = sides[place];
    const { sampleWeight = null } = requireOptions(options, ["sampleWeight"], "The options of ops.loss()");
    const parts = side.objectiveParts();
    if (parts === null) {
        throw new TypeError("ops.loss(): this model trains in phases, whose objectives are each phase's own: fit() trains it.");
    }
    const pass = trainingPassOf(record, place, outputs);
    const copied = new Map(pass.copied);
    targetsOf(graph, parts, targets, pass.batch).forEach((target, position) => copied.set(parts.targets[position], target));
    if (parts.sampleWeight !== null) {
        copied.set(parts.sampleWeight, sampleWeightOf(graph, ops, sampleWeight, pass.batch));
    } else if (sampleWeight !== null) {
        throw new TypeError("ops.loss(): this model takes no sample weights: create it with \"sampleWeights\": true.");
    }
    copyNodes(graph, parts.nodes, copied, pass.batch, { "read": (node) => cachedRead(graph, record, pass.prefix, side.trainingPass().graph.getVariable(node.attrs.variable)) });
    const losses = parts.losses.map(({ name, training, weight }) => ({ name, "training": copied.get(training), "weight": weight === null ? null : copied.get(weight) }));
    return side.objective(graph, ops, losses, pass.extras) ?? ops.constant(0, [], "float32");
}

// The training pass of the model in `place` that gave `outputs`: all of its outputs, or the one
// of a model with one output.
function trainingPassOf(record, place, outputs) {
    const passes = record.trainings.get(place) ?? [];
    const found = passes.find((pass) => (Array.isArray(outputs)
        ? outputs.length === pass.outputs.length && outputs.every((output, index) => output === pass.outputs[index])
        : pass.outputs.length === 1 && outputs === pass.outputs[0]));
    if (found === undefined) {
        throw new TypeError("ops.loss() takes the outputs of a training pass of the model in this call, ops.predict(model, inputs, { \"training\": true }): every output of it, as its array form gives them, or the one of a model with one output.");
    }
    return found;
}

// The targets given, checked: one value per target of the model's losses (an array; one value
// alone where there is one target), values of the call of the target's shape after the batch
// dimension and of its dtype; none for a model without losses.
function targetsOf(graph, parts, targets, batch) {
    const wanted = parts.targets;
    if (wanted.length === 0) {
        if (targets !== undefined && !(Array.isArray(targets) && targets.length === 0)) {
            throw new TypeError("ops.loss(): this model has no losses, so it takes no targets: its objective is what its layers add (regularizers, addLoss()), 0 where they add nothing.");
        }
        return [];
    }
    const given = Array.isArray(targets) ? targets : wanted.length === 1 && targets !== undefined ? [targets] : null;
    if (given === null || given.length !== wanted.length) {
        throw new TypeError(`ops.loss(): the model's losses take ${wanted.length} target(s), one per output, as an array${wanted.length === 1 ? " or one value" : ""}, but got ${Array.isArray(targets) ? `an array of ${targets.length}` : describeArgument(targets)}.`);
    }
    given.forEach((target, position) => {
        const { shape, dtype } = wanted[position];
        if (!(target instanceof SymbolicTensor) || target.graph !== graph) {
            throw new TypeError(`ops.loss(): target ${position} is ${target instanceof SymbolicTensor ? "a value of another graph" : describeArgument(target)}, but it must be a value of this call.`);
        }
        const expected = [batch, ...shape.slice(1)];
        if (target.shape.length !== expected.length || target.shape.some((dimension, axis) => dimension !== expected[axis])) {
            throw new RangeError(`ops.loss(): target ${position} must have shape ${formatShape(expected)} (the pass's batch, then the target's shape), but has ${formatShape(target.shape)}.`);
        }
        if (target.dtype !== dtype) {
            throw new TypeError(`ops.loss(): target ${position} must be "${dtype}", as the loss takes it, but is "${target.dtype}": ops.cast() converts a value.`);
        }
    });
    return given;
}

// The samples' weights of a model that takes them: the value given, of shape [batch] in float32,
// or where none is, 1 for each, as fit() feeds them.
function sampleWeightOf(graph, ops, given, batch) {
    if (given === null) {
        return ops.broadcastTo(ops.constant(1, [], "float32"), [batch]);
    }
    if (!(given instanceof SymbolicTensor) || given.graph !== graph || given.shape.length !== 1 || given.shape[0] !== batch || given.dtype !== "float32") {
        throw new TypeError(`ops.loss(): "sampleWeight" must be a value of the call of shape [${batch}] (the pass's batch) and dtype "float32", one weight per sample.`);
    }
    return given;
}
