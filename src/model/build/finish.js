// The part of a model's graph that follows from its parts and an optimizer: the loss sums
// that steps fetch, the objective, its gradients and the optimizer's update. buildModel() and
// rebuildModel() both end in finishModel(), in the same order, which is why a resumed
// checkpoint trains bit for bit like the uninterrupted model. A model on several resources gets
// its training step split in two (split.js), and the same objective and gradients.

import { gradients } from "../../core/compiler/autodiff.js";
import { layersOfManyOps } from "../../core/compiler/diagnostics.js";
import { getDType } from "../../core/dtype/index.js";
import { accumulate, applyAccumulated, batchWeight } from "./accumulate.js";
import { predictedOf } from "./description.js";
import { optimizerUpdate, withScope } from "./scope.js";
import { replicatedVariables, splitTraining } from "./split.js";

// The graph input that the learning rate of a training step is fed to.
export const LEARNING_RATE = "optimizer:learningRate";

// What the mean loss of a batch is divided by where its samples have weights ([batch]): their mean
// weight, so that the quotient is the weighted sum over the sum of the weights; 1 where every
// weight is 0, as the losses then are.
function divisorOf(graph, ops, { name, weight }) {
    return withScope(graph, `loss:${name}`, () => {
        const mean = ops.reduceMean(weight);
        return ops.select(ops.greater(mean, 0), mean, 1);
    });
}

/**
 * Emits the part of a model that follows from `parts` and an optimizer (see the parts of a
 * model in index.js), and returns what the model runs: { graph, parts, optimizer, inputNames,
 * targetNames, sampleWeight, lossDivisors, train, split, apply, accumulation, evaluate, predict, master, decoding, decode, prefill,
 * masterVariables, manyOps, metricResults, metricVariables }. `decoding` is the part of a model
 * that generates (decoding.js), `decode` and `prefill` its steps; else all three are null. Without an optimizer the model has no training step: `train` and `split`
 * are null; without losses (an import that predicts: decision 15 of the model formats plan) it
 * has no objective, so neither, and no evaluation step: `evaluate` and `master.evaluate` are null. With `parallel` (a model on several resources), its training step is `split` (see
 * split.js), and `train` is null; otherwise `split` is. With `accumulation`, the optimizer's
 * accumulationSteps, above 1, `train` or the update step only add the gradients up, and `apply`
 * runs the optimizer on them (accumulate.js); else `apply` is null. A step's loss sums are one per loss, then
 * the sum of the weights of each loss that has them: `lossDivisors` gives its position, per loss,
 * or null (meanLosses() in feeds.js).
 */
export function finishModel(graph, ops, parts, optimizer, { parallel = false } = {}) {
    const { losses, metrics, outputs } = parts;
    const weighted = losses.filter((loss) => loss.weight !== null);
    // Fetched as sums, so that the host can average over all samples of an epoch.
    const sumOf = ({ name }, values) => withScope(graph, `loss:${name}`, () => ops.reduceSum(ops.cast(values, "float64")));
    const sumsOf = (pass) => [...losses.map((loss) => sumOf(loss, loss[pass])), ...weighted.map((loss) => sumOf(loss, loss.weight))];

    let train = null;
    let split = null;
    let apply = null;
    // How many batches make one update of the optimizer (accumulate.js).
    const accumulation = optimizer?.accumulationSteps ?? 1;
    if (optimizer && losses.length > 0) {
        // On several resources, a share divides by the mean weight of the whole batch, which it is
        // fed: averaged by the shares' sizes, the gradients are then the whole batch's.
        const divisors = new Map(weighted.map((loss, index) => {
            const divisor = divisorOf(graph, ops, loss);
            const input = `divisor:${index}`;
            return [loss, { divisor, input, "value": parallel ? ops.input(input, [], divisor.dtype) : divisor }];
        }));
        // The value that training minimises: the weighted mean losses, plus terms from layers.
        let objective = null;
        losses.forEach((loss, index) => {
            const mean = ops.reduceMean(loss.training);
            const term = ops.mul(divisors.has(loss) ? ops.div(mean, divisors.get(loss).value) : mean, parts.lossWeights[index]);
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
        const accumulated = accumulation === 1 ? null : {
            "add": (names, values) => accumulate(graph, ops, names, values, batchWeight(graph, ops, losses, parallel)),
            "apply": (names) => applyAccumulated(graph, ops, optimizer, names, learningRateInput)
        };
        if (parallel) {
            split = splitTraining(graph, ops, { parts, optimizer, "losses": sumsOf("training"), "divisors": [...divisors.values()], byVariable, learningRateInput, accumulated, "gradientDType": parallel?.gradientDType ?? null });
            apply = split.apply;
        } else if (accumulated) {
            const trained = [...byVariable.keys()];
            train = {
                "fetches": sumsOf("training"),
                "assigns": [...parts.trainingAssigns, ...metrics.updates.training, ...accumulated.add(trained, trained.map((name) => byVariable.get(name)))]
            };
            apply = accumulated.apply(trained);
        } else {
            const trained = [...byVariable.keys()];
            const optimizerAssigns = optimizerUpdate(graph, ops, optimizer, trained, trained.map((name) => byVariable.get(name)), learningRateInput);
            train = {
                "fetches": sumsOf("training"),
                "assigns": [...parts.trainingAssigns, ...metrics.updates.training, ...optimizerAssigns]
            };
        }
    }

    // Emitted after the training step, as they always were.
    const evaluate = losses.length === 0 ? null : { "fetches": sumsOf("inference"), "assigns": metrics.updates.inference };
    const master = outputs.master === null ? null : {
        "evaluate": losses.length === 0 ? null : { "fetches": sumsOf("master"), "assigns": metrics.updates.master },
        "predict": { "fetches": predictedOf(parts, "master") }
    };
    // On several resources, what every one but the primary reads: in its gradient step (where
    // the model trains) and in its evaluations.
    // Each replica's residuals of gradients that travel narrower are its own, never given it.
    const replicated = parallel ? replicatedVariables([...(split ? [split.gradients] : []), evaluate, master?.evaluate].filter(Boolean), [...metrics.variables, ...split?.residuals ?? []]) : null;
    const masterVariables = [...graph.variables.values()].filter((variable) => variable.masterDType !== variable.dtype);
    // With generation: a step of the decoding pass, the model outputs and then the states it
    // leaves; and a prompt's inference pass with what the states start from, where it gives that.
    const { decoding = null } = parts;
    const decode = decoding === null ? null : { "fetches": [...decoding.outputs, ...decoding.states.map((state) => state.output)] };
    const prefill = decoding?.prefill ? { "fetches": [...outputs.inference, ...decoding.prefill] } : null;
    return {
        graph,
        parts,
        optimizer,
        "inputNames": parts.inputNames,
        "targetNames": parts.targetNames,
        "sampleWeight": parts.sampleWeight,
        "lossDivisors": losses.map((loss) => (loss.weight === null ? null : losses.length + weighted.indexOf(loss))),
        train,
        split,
        apply,
        accumulation,
        replicated,
        evaluate,
        // An output's prediction where it has one; generation (prefill, decode) reads the outputs.
        "predict": { "fetches": predictedOf(parts, "inference") },
        master,
        decoding,
        decode,
        prefill,
        masterVariables,
        // Layers of many ops, for a "many-ops" warning in model.diagnostics().
        "manyOps": layersOfManyOps(predictedOf(parts, "inference")),
        "metricResults": metrics.results,
        "metricVariables": metrics.variables
    };
}
