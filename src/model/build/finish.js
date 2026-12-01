// The part of a model's graph that follows from its parts and an optimizer: the loss sums
// that steps fetch, the objective, its gradients and the optimizer's update. buildModel() and
// rebuildModel() both end in finishModel(), in the same order, which is why a resumed
// checkpoint trains bit for bit like the uninterrupted model. A model on several resources gets
// its training step split in two (split.js), and the same objective and gradients.

import { gradients } from "../../core/compiler/autodiff.js";
import { getDType } from "../../core/dtype/index.js";
import { assignsOf, withMasterReads, withScope } from "./scope.js";
import { replicatedVariables, splitTraining } from "./split.js";

// The graph input that the learning rate of a training step is fed to.
export const LEARNING_RATE = "optimizer:learningRate";

/**
 * Emits the part of a model that follows from `parts` and an optimizer (see the parts of a
 * model in index.js), and returns what the model runs: { graph, parts, optimizer, inputNames,
 * targetNames, train, split, evaluate, predict, master, masterVariables, metricResults,
 * metricVariables }. Without an optimizer the model has no training step: `train` and `split`
 * are null. With `parallel` (a model on several resources), its training step is `split` (see
 * split.js), and `train` is null; otherwise `split` is.
 */
export function finishModel(graph, ops, parts, optimizer, { parallel = false } = {}) {
    const { losses, metrics, outputs } = parts;
    // Fetched as sums, so that the host can average over all samples of an epoch.
    const sumsOf = (pass) => losses.map((loss) => withScope(graph, `loss:${loss.name}`, () => ops.reduceSum(ops.cast(loss[pass], "float64"))));

    let train = null;
    let split = null;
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
        // The learning rate is fed in float64, so that an optimizer can use it at the precision
        // of its variables.
        const learningRateInput = () => ops.input(LEARNING_RATE, [], "float64");
        if (parallel) {
            split = splitTraining(graph, ops, { parts, optimizer, "losses": sumsOf("training"), byVariable, learningRateInput });
        } else {
            const trained = [...byVariable.keys()];
            const clipped = optimizer.clip(ops, trained.map((name) => byVariable.get(name)));
            const updates = trained.map((name, index) => ({ "variable": graph.getVariable(name), "gradient": clipped[index] }));
            const learningRate = learningRateInput();
            // An optimizer reads and updates what is kept: the masters of narrow variables.
            const optimizerAssigns = withMasterReads(graph, () => withScope(graph, "optimizer", () => assignsOf(graph, () => optimizer.apply(graph, ops, updates, learningRate)).assigns));
            train = {
                "fetches": sumsOf("training"),
                "assigns": [...parts.trainingAssigns, ...metrics.updates.training, ...optimizerAssigns]
            };
        }
    }

    // Emitted after the training step, as they always were.
    const evaluate = { "fetches": sumsOf("inference"), "assigns": metrics.updates.inference };
    const master = outputs.master === null ? null : {
        "evaluate": { "fetches": sumsOf("master"), "assigns": metrics.updates.master },
        "predict": { "fetches": outputs.master }
    };
    if (split) {
        // What every resource reads: in its gradient step and in its evaluations.
        split.replicated = replicatedVariables([split.gradients, evaluate, ...(master ? [master.evaluate] : [])], metrics.variables);
    }
    const masterVariables = [...graph.variables.values()].filter((variable) => variable.masterDType !== variable.dtype);
    return {
        graph,
        parts,
        optimizer,
        "inputNames": parts.inputNames,
        "targetNames": parts.targetNames,
        train,
        split,
        evaluate,
        "predict": { "fetches": outputs.inference },
        master,
        masterVariables,
        "metricResults": metrics.results,
        "metricVariables": metrics.variables
    };
}
