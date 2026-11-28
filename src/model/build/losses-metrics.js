// The losses and metrics of a model, emitted for each pass through the layers (training,
// inference, and master where there are master weights): a new model's, or those that
// replace a loaded model's.

import { BATCH } from "../../core/graph/batch.js";
import { SymbolicTensor } from "../../core/graph/graph.js";
import { sameShape } from "../../core/graph/shape.js";
import { metricState } from "../../metrics/index.js";
import { assignsOf, withScope } from "./scope.js";

// The loss of every sample (shape [batch]) for each loss and each pass that exists:
// [{ name, training, inference, master }].
export function emitLosses(graph, ops, losses, targets, passes) {
    const perPass = (values) => (values === null ? null : losses.map((loss, index) => {
        const perSample = withScope(graph, `loss:${loss.name}`, () => loss.call(targets[index], values[index], ops));
        if (!(perSample instanceof SymbolicTensor) || perSample.graph !== graph || !sameShape(perSample.shape, [BATCH])) {
            throw new RangeError(`Loss "${loss.name}" must return one value per sample (shape [batch]).`);
        }
        return perSample;
    }));
    const training = perPass(passes.training);
    const inference = perPass(passes.inference);
    const master = perPass(passes.master);
    return losses.map((loss, index) => ({ "name": loss.name, "training": training[index], "inference": inference[index], "master": master?.[index] ?? null }));
}

// The metrics: their accumulators, declared once; their updates, per pass; their results.
export function emitMetrics(graph, ops, metrics, targets, passes) {
    const variables = [];
    metrics.forEach((metric, index) => {
        const state = metricState(metric);
        const before = new Set(graph.variables.keys());
        state.building = { graph, "prefix": `metric:${index}:${metric.name}` };
        try {
            metric.build();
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
