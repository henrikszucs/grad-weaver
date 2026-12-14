// The losses and metrics of a model, emitted for each pass through the layers (training,
// inference, and master where there are master weights): a new model's, or those that
// replace a loaded model's. And the targets they compare the outputs with, in the format that
// the losses ask for (Loss.targetOf()).

import { inDType } from "../../activations/shared.js";
import { getDType, hasDType, sameDType } from "../../core/dtype/index.js";
import { BATCH } from "../../core/graph/batch.js";
import { SymbolicTensor } from "../../core/graph/graph.js";
import { formatShape, sameShape } from "../../core/graph/shape.js";
import { inFloats } from "../../losses/loss.js";
import { metricState } from "../../metrics/index.js";
import { assignsOf, withScope } from "./scope.js";

// What targetOf() of a loss or metric gives for an output, checked: { shape, dtype }, the shape
// with the batch dimension itself first, then sizes.
function targetFormat(owner, who, output) {
    const format = owner.targetOf(output);
    const shape = format?.shape;
    if (!Array.isArray(shape) || shape[0] !== BATCH || !shape.slice(1).every((size) => Number.isInteger(size) && size >= 0)) {
        throw new TypeError(`${who}: targetOf() must give { shape, dtype }, the shape with the batch dimension first and sizes after it.`);
    }
    if (!hasDType(format.dtype)) {
        throw new TypeError(`${who}: targetOf() gave the dtype ${String(format.dtype)}, which is not one.`);
    }
    return { "shape": [...shape], "dtype": getDType(format.dtype).name };
}

const describe = ({ shape, dtype }) => `${formatShape(shape)} of ${dtype}`;
const sameFormat = (a, b) => sameShape(a.shape, b.shape) && sameDType(a.dtype, b.dtype);

/**
 * The format of the targets of each model output (the outputs of the training pass): what its
 * loss asks for, which its metrics must take too.
 */
export function targetFormats(outputs, losses, metrics) {
    return outputs.map((output, index) => {
        const loss = losses[index];
        const format = targetFormat(loss, `Loss "${loss.name}"`, output);
        for (const metric of metrics.filter((each) => each.output === index)) {
            const wanted = targetFormat(metric, `Metric "${metric.name}"`, output);
            if (!sameFormat(wanted, format)) {
                throw new TypeError(`Metric "${metric.name}" takes targets of ${describe(wanted)} for output ${index}, but loss "${loss.name}" takes ${describe(format)}. A metric must take the targets of its output's loss: for class numbers, SparseCategoricalAccuracy, or a metric's kind "sparse".`);
            }
        }
        return format;
    });
}

/**
 * The targets of a model with phases (phases.js), which has no losses: one for each output that
 * a metric measures, in the format its metrics ask for. [{ output, shape, dtype }], in the
 * outputs' order.
 */
export function metricTargets(outputs, metrics) {
    const measured = [...new Set(metrics.map((metric) => metric.output))].sort((a, b) => a - b);
    return measured.map((output) => {
        const [first, ...others] = metrics.filter((metric) => metric.output === output);
        const format = targetFormat(first, `Metric "${first.name}"`, outputs[output]);
        for (const metric of others) {
            const wanted = targetFormat(metric, `Metric "${metric.name}"`, outputs[output]);
            if (!sameFormat(wanted, format)) {
                throw new TypeError(`Metric "${metric.name}" takes targets of ${describe(wanted)} for output ${output}, but metric "${first.name}" takes ${describe(format)}. The metrics of one output take the same targets.`);
            }
        }
        return { output, ...format };
    });
}

/**
 * Checks that the losses or metrics that replace a loaded model's take the targets it keeps
 * (graph inputs, one per output). `replacing` is [{ kind: "Loss" or "Metric", owner, index }],
 * and `kept` names what the kept targets were made for: "losses" or "metrics".
 */
export function checkTargets(targets, outputs, replacing, kept) {
    for (const { kind, owner, index } of replacing) {
        const wanted = targetFormat(owner, `${kind} "${owner.name}"`, outputs[index]);
        const target = { "shape": targets[index].shape, "dtype": targets[index].dtype };
        if (!sameFormat(wanted, target)) {
            throw new TypeError(`${kind} "${owner.name}" takes targets of ${describe(wanted)} for output ${index}, but the loaded model's ${kept} take ${describe(target)}. Give "${kept}" too, so that the targets can change.`);
        }
    }
}

// The graph input of the samples' weights, of a model with `sampleWeights`: float32 [batch].
export const SAMPLE_WEIGHT = "sampleWeight";

// What each sample weighs in the mean of a loss, [batch] in float32: the loss's own weights (of its
// classes) times the sample's (`sampleWeight`, or null). Null where the mean divides by the number
// of samples: without weights, or by the loss's `divideBy`. The same for every pass.
function emitWeight(graph, ops, loss, target, sampleWeight) {
    if (loss.divideBy === "samples") {
        return null;
    }
    return withScope(graph, `loss:${loss.name}`, () => {
        const own = loss.weightOf(target, ops);
        if (own === null) {
            return sampleWeight;
        }
        if (!(own instanceof SymbolicTensor) || own.graph !== graph || !sameShape(own.shape, [BATCH])) {
            throw new RangeError(`Loss "${loss.name}": weightOf() must return one value per sample (shape [batch]), or null.`);
        }
        const weight = inDType(ops, own, "float32");
        return sampleWeight === null ? weight : ops.mul(weight, sampleWeight);
    });
}

// The loss of every sample (shape [batch]), times its weight where samples have one
// (`sampleWeight`, or null), for each loss and each pass that exists, and what the samples weigh in
// the loss's mean (emitWeight()): [{ name, training, inference, master, weight }].
export function emitLosses(graph, ops, losses, targets, passes, sampleWeight) {
    const perPass = (values) => (values === null ? null : losses.map((loss, index) => {
        const perSample = withScope(graph, `loss:${loss.name}`, () => loss.call(targets[index], values[index], ops));
        if (!(perSample instanceof SymbolicTensor) || perSample.graph !== graph || !sameShape(perSample.shape, [BATCH])) {
            throw new RangeError(`Loss "${loss.name}" must return one value per sample (shape [batch]).`);
        }
        return sampleWeight === null ? perSample : withScope(graph, `loss:${loss.name}`, () => ops.mul(inFloats(perSample, ops), sampleWeight));
    }));
    const training = perPass(passes.training);
    const inference = perPass(passes.inference);
    const master = perPass(passes.master);
    return losses.map((loss, index) => ({
        "name": loss.name,
        "training": training[index],
        "inference": inference[index],
        "master": master?.[index] ?? null,
        "weight": emitWeight(graph, ops, loss, targets[index], sampleWeight)
    }));
}

// The metrics: their accumulators, declared once; their updates, per pass; their results.
// `targets` are by output (of a model with phases, only of the outputs that metrics measure).
export function emitMetrics(graph, ops, metrics, targets, passes) {
    const variables = [];
    metrics.forEach((metric, index) => {
        const state = metricState(metric);
        const before = new Set(graph.variables.keys());
        state.building = { graph, "prefix": `metric:${index}:${metric.name}` };
        try {
            metric.build(passes.training[metric.output].shape.slice(1));
        } finally {
            state.building = null;
        }
        variables.push(...[...graph.variables.keys()].filter((name) => !before.has(name)));
    });
    const updatesOf = (values) => (values === null ? [] : assignsOf(graph, () => {
        metrics.forEach((metric) => withScope(graph, `metric:${metric.name}`, () => metric.update(targets[metric.output], values[metric.output], ops)));
    }).assigns);
    const updates = { "training": updatesOf(passes.training), "inference": updatesOf(passes.inference), "master": updatesOf(passes.master) };
    const results = metrics.map((metric) => {
        const result = withScope(graph, `metric:${metric.name}`, () => metric.result(ops));
        if (!(result instanceof SymbolicTensor) || result.graph !== graph || result.shape.length !== 0) {
            throw new RangeError(`Metric "${metric.name}": result() must return a scalar.`);
        }
        return result;
    });
    return { "names": metrics.map((metric) => metric.name), variables, updates, results };
}
