// The metrics of classes on a GPU backend against the CPU, for the WebGPU and the WebGL cases: free
// of Node, so that a browser's page runs it.

import gw from "../../src/index.js";
import { Random } from "../../src/core/random.js";

const { AUC, F1, MeanIoU, Precision, Recall, SparseTopKCategoricalAccuracy, TopKCategoricalAccuracy } = gw.metrics;
const CLASSES = 5;
const POSITIONS = 4;

// Each kind's loss and metrics. Only AUC calculates with the scores (a sigmoid), which may move one
// that is at a threshold; the others compare them, and must count exactly the same.
const KINDS = {
    "binary": { "loss": gw.losses.BinaryCrossEntropy, "metrics": () => [new Precision(), new Recall(), new F1(), new MeanIoU(), new AUC(), new AUC({ "curve": "pr" })] },
    "categorical": { "loss": gw.losses.SoftmaxCrossEntropy, "metrics": () => [new F1({ "kind": "categorical" }), new MeanIoU({ "kind": "categorical" }), new TopKCategoricalAccuracy({ "k": 2 })] },
    "sparse": {
        "loss": gw.losses.SparseSoftmaxCrossEntropy,
        "metrics": () => [
            new Precision({ "kind": "sparse", "average": "weighted" }), new Recall({ "kind": "sparse", "classId": 2 }), new F1({ "kind": "sparse", "ignoreClass": 1 }),
            new MeanIoU({ "kind": "sparse" }), new SparseTopKCategoricalAccuracy({ "k": 2 }), new SparseTopKCategoricalAccuracy({ "k": 3, "ignoreClass": 1 })
        ]
    }
};

/**
 * Evaluates a model whose output is its input with the metrics of classes on `resource`. Resolves
 * to [{ kind, name, value, exact, plan }], one for each metric: whether it must be the CPU's
 * exactly, and the nodes of its update in the plan.
 */
export async function classMetricsOn(resource) {
    const random = new Random(23, "metric models");
    const samples = Array.from({ "length": 30 }, () => {
        const y = Array.from({ "length": POSITIONS }, () => random.below(CLASSES));
        return { y, "x": Array.from({ "length": POSITIONS * CLASSES }, (_, index) => Math.fround(random.normal() + (y[Math.floor(index / CLASSES)] === index % CLASSES ? 1 : 0))) };
    });
    const results = [];
    for (const [kind, { loss, metrics }] of Object.entries(KINDS)) {
        const input = new gw.layers.Input({ "shape": [POSITIONS, CLASSES] });
        const measured = metrics();
        const model = await gw.model.create({ "inputs": [input], "outputs": [input], "losses": [new loss()], "metrics": measured, "optimizer": new gw.optimizers.Adam(), "resources": [resource] });
        const dataset = new gw.data.Dataset(async ({ x, y }) => ({
            "x": new gw.data.Tensor(x, [POSITIONS, CLASSES]),
            "y": kind === "sparse"
                ? new gw.data.Tensor(y, [POSITIONS], { "dtype": "int32" })
                : new gw.data.Tensor(y.flatMap((target) => Array.from({ "length": CLASSES }, (_, index) => (index === target ? 1 : 0))), [POSITIONS, CLASSES])
        }), { "batch": 8 });
        dataset.add(...samples);
        const { "metrics": values } = await model.evaluate(dataset);
        const { nodes } = model.plan();
        measured.forEach((metric, index) => results.push({
            kind, "name": metric.name.replace(/_\d+$/, ""), "value": values[index], "exact": !(metric instanceof AUC),
            "plan": nodes.filter((node) => node.layer.split(", ").includes(`metric:${metric.name}`))
        }));
        await model.dispose();
    }
    return results;
}

/**
 * Compares the metrics on a GPU resource with a CPU's: calls check(condition, message) for each.
 * Resolves to what ran on the GPU resource (classMetricsOn()).
 */
export async function classMetricsAgree(gpu, cpu, check) {
    const expected = await classMetricsOn(cpu);
    const actual = await classMetricsOn(gpu);
    actual.forEach(({ kind, name, value, exact }, index) => {
        const difference = Math.abs(value - expected[index].value);
        check(exact ? difference === 0 : difference < 5e-3, `${kind} ${name}: ${value} on the GPU, ${expected[index].value} on the CPU`);
    });
    return actual;
}
