// Loss scaling (an optimizer's lossScale, optimizers/loss-scale.js), as PyTorch's GradScaler: the
// objective is multiplied by the scale, a float32 variable of the optimizer ("optimizer/lossScale";
// where it is dynamic, with its count of steps since it last changed, "optimizer/lossScaleSteps"),
// so that the gradients, float16 where the layers are, grow by it and those that would underflow
// do not. The update multiplies each gradient by the scale's reciprocal, in float32 at least,
// before clipping, and checks them all: where one holds a value that is not finite, the step
// assigns no weight, optimizer state, count of updates or average (Graph.assignGuard), and a
// dynamic scale is multiplied by backoffFactor; after growthInterval steps without such a value,
// by growthFactor. What the training pass assigns (a batch normalization's averages) and the
// metrics update anyway, as PyTorch's forward pass did before its scaler looked.

import { inDType } from "../../activations/shared.js";
import { getDType } from "../../core/dtype/index.js";
import { neededNodes } from "../../core/runtime/step.js";
import { Constant } from "../../initializers/index.js";
import { lossScaling } from "../../optimizers/loss-scale.js";

const SCALE = "optimizer/lossScale";
const STEPS = "optimizer/lossScaleSteps";

// graph -> Map(the name of a scale's variable -> { setting, scale, steps }): the scalings of the
// optimizers whose objectives were scaled (a phase's under its own names, Graph.variableName).
const SCALINGS = new WeakMap();

// The name that `name` is declared under now: a phase's optimizer's own.
const declared = (graph, name) => (graph.variableName === null ? name : graph.variableName(name));

// Whether the training pass that ends in `objective` calculates anything in float16.
const inFloat16 = (objective) => [...neededNodes([objective], [])].some((node) => node.outputs.some((output) => output.dtype === "float16"));

/**
 * What a training step differentiates: `objective` times the loss scale of `optimizer`, in float32
 * at least, where it scales (its lossScale; "auto" where the pass calculates in float16), with the
 * scale's variables declared; else `objective` itself, and nothing is emitted. Emitted in the
 * caller's scope, as is all of this file.
 */
export function scaledObjective(graph, ops, optimizer, objective) {
    const setting = lossScaling(optimizer.lossScale ?? "auto", inFloat16(objective));
    if (setting === null) {
        return objective;
    }
    const scale = graph.addVariable(SCALE, [], { "dtype": "float32", "trainable": false, "initializer": new Constant({ "value": setting.initial }) });
    const steps = setting.dynamic ? graph.addVariable(STEPS, [], { "dtype": "int32", "trainable": false }) : null;
    const scalings = SCALINGS.get(graph) ?? new Map();
    scalings.set(scale.name, { setting, scale, steps });
    SCALINGS.set(graph, scalings);
    const value = getDType(objective.dtype).bits < 32 ? ops.cast(objective, "float32") : objective;
    return ops.mul(value, inDType(ops, ops.read(scale), value.dtype));
}

/** The scaling of the optimizer whose update is emitted now ({ setting, scale, steps }), or null. */
export const scalingOf = (graph) => SCALINGS.get(graph)?.get(declared(graph, SCALE)) ?? null;

/** Whether any optimizer of `graph` scales its objective. */
export const scalesLosses = (graph) => (SCALINGS.get(graph)?.size ?? 0) > 0;

/**
 * Whether every value of `values` is finite, a bool scalar: a value that is not finite makes the
 * sum of its tensor times 0 NaN, where every other gives 0.
 */
export function allFinite(ops, values) {
    let sum = null;
    for (const value of values) {
        const zeros = inDType(ops, ops.reduceSum(ops.mul(value, 0)), "float32");
        sum = sum === null ? zeros : ops.add(sum, zeros);
    }
    return sum === null ? ops.constant(1, [], "bool") : ops.isFinite(sum);
}

/**
 * The gradients of an update times the scale's reciprocal (as GradScaler unscales them), in
 * float32 at least, and whether all of them are finite: { gradients, finite }.
 */
export function unscaled(ops, { scale }, gradients) {
    const inverse = ops.div(1, ops.read(scale));
    const multiplied = gradients.map((gradient) => {
        const dtype = getDType(gradient.dtype).bits < 32 ? "float32" : gradient.dtype;
        return ops.mul(inDType(ops, gradient, dtype), inDType(ops, inverse, dtype));
    });
    return { "gradients": multiplied, "finite": allFinite(ops, multiplied) };
}

/** What `emit()` gives, every ops.assign() it makes assigning only where `finite` is true (or always, for null). */
export function guarded(graph, finite, emit) {
    const previous = graph.assignGuard;
    graph.assignGuard = finite;
    try {
        return emit();
    } finally {
        graph.assignGuard = previous;
    }
}

/**
 * Emits the dynamic scale's change after an update: times backoffFactor, its count back to 0, where
 * `finite` is false; else its count one more, and where that reaches growthInterval, the scale
 * times growthFactor (where that is finite, as GradScaler's) and the count back to 0. A fixed scale
 * emits nothing.
 */
export function updateScale(ops, { setting, scale, steps }, finite) {
    if (!setting.dynamic) {
        return;
    }
    const value = ops.read(scale);
    const count = ops.add(ops.read(steps), 1);
    const reached = ops.greater(count, setting.growthInterval - 1);
    const grown = ops.mul(value, setting.growthFactor);
    const kept = ops.select(ops.logicalAnd(reached, ops.isFinite(grown)), grown, value);
    ops.assign(scale, ops.select(finite, kept, ops.mul(value, setting.backoffFactor)));
    ops.assign(steps, ops.select(ops.logicalAnd(finite, ops.logicalNot(reached)), count, 0));
}
