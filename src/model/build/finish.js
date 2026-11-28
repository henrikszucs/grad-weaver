// The part of a model's graph that follows from its parts and an optimizer: the loss sums
// that steps fetch, the objective, its gradients and the optimizer's update. buildModel() and
// rebuildModel() both end in finishModel(), in the same order, which is why a resumed
// checkpoint trains bit for bit like the uninterrupted model.

import { gradients } from "../../core/compiler/autodiff.js";
import { getDType } from "../../core/dtype/index.js";
import { assignsOf, withMasterReads, withScope } from "./scope.js";

// The graph input that the learning rate of a training step is fed to.
export const LEARNING_RATE = "optimizer:learningRate";

/**
 * Emits the part of a model that follows from `parts` and an optimizer (see the parts of a
 * model in index.js), and returns what the model runs: { graph, parts, optimizer, inputNames,
 * targetNames, train, evaluate, predict, master, masterVariables, metricResults,
 * metricVariables }. Without an optimizer the model has no training step: `train` is null.
 */
export function finishModel(graph, ops, parts, optimizer) {
    const { losses, metrics, outputs } = parts;
    // Fetched as sums, so that the host can average over all samples of an epoch.
    const sumsOf = (pass) => losses.map((loss) => withScope(graph, `loss:${loss.name}`, () => ops.reduceSum(ops.cast(loss[pass], "float64"))));

    let train = null;
    if (optimizer) {
        // The value that training minimises: the weighted mean losses, plus terms from layers.
        let objective = null;
        losses.forEach((loss, index) => {
            const term = ops.mul(ops.reduceMean(loss.training), parts.lossWeights[index]);
            objective = objective ? ops.add(objective, term) : term;
        });
        for (const extra of parts.extraLosses) {
            objective = ops.add(objective, extra);
        }
        if (getDType(objective.dtype).kind !== "float") {
            throw new TypeError("The losses must be float values.");
        }

        // Gradients with respect to every read of a trainable variable. A variable that is
        // read in several places (a shared layer) gets the sum.
        const reads = graph.nodes.filter((node) => node.op === "read" && node.id < objective.node.id && graph.getVariable(node.attrs.variable).trainable);
        const readGradients = gradients(graph, ops, objective, reads.map((node) => node.outputs[0]));
        const byVariable = new Map();
        reads.forEach((node, index) => {
            const gradient = readGradients[index];
            if (gradient) {
                const previous = byVariable.get(node.attrs.variable);
                byVariable.set(node.attrs.variable, previous ? ops.add(previous, gradient) : gradient);
            }
        });
        const trained = [...byVariable.keys()];
        const clipped = optimizer.clip(ops, trained.map((name) => byVariable.get(name)));
        const updates = trained.map((name, index) => ({ "variable": graph.getVariable(name), "gradient": clipped[index] }));

        // Fed in float64, so that an optimizer can use it at the precision of its variables.
        const learningRate = ops.input(LEARNING_RATE, [], "float64");
        // An optimizer reads and updates what is kept: the masters of narrow variables.
        const optimizerAssigns = withMasterReads(graph, () => withScope(graph, "optimizer", () => assignsOf(graph, () => optimizer.apply(graph, ops, updates, learningRate)).assigns));
        train = {
            "fetches": sumsOf("training"),
            "assigns": [...parts.trainingAssigns, ...metrics.updates.training, ...optimizerAssigns]
        };
    }

    const masterVariables = [...graph.variables.values()].filter((variable) => variable.masterDType !== variable.dtype);
    return {
        graph,
        parts,
        optimizer,
        "inputNames": parts.inputNames,
        "targetNames": parts.targetNames,
        train,
        "evaluate": { "fetches": sumsOf("inference"), "assigns": metrics.updates.inference },
        "predict": { "fetches": outputs.inference },
        "master": outputs.master === null ? null : {
            "evaluate": { "fetches": sumsOf("master"), "assigns": metrics.updates.master },
            "predict": { "fetches": outputs.master }
        },
        masterVariables,
        "metricResults": metrics.results,
        "metricVariables": metrics.variables
    };
}
