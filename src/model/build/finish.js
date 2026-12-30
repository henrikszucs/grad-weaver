// The part of a model's graph that follows from its parts and an optimizer: the loss sums
// that steps fetch, the objective, its gradients and the optimizer's update. buildModel() and
// rebuildModel() both end in finishModel(), in the same order, which is why a resumed
// checkpoint trains bit for bit like the uninterrupted model. A model on several resources gets
// its training step split in two (split.js), and the same objective and gradients.

import { gradientDType } from "../../core/compiler/autodiff.js";
import { layersOfManyOps } from "../../core/compiler/diagnostics.js";
import { getDType } from "../../core/dtype/index.js";
import { accumulate, applyAccumulated, batchWeight } from "./accumulate.js";
import { averagesOf } from "./average.js";
import { predictedOf } from "./description.js";
import { scaledObjective, scalesLosses } from "./loss-scale.js";
import { emitPhases, requireOneAccumulation, variableGradients } from "./phases.js";
import { optimizerUpdate, withScope } from "./scope.js";
import { GRADIENT, replicatedVariables, splitTraining } from "./split.js";

// The graph input that the learning rate of a training step is fed to.
export const LEARNING_RATE = "optimizer:learningRate";

// What the mean loss of a batch is divided by where its samples have weights ([batch]): their mean
// weight, so that the quotient is the weighted sum over the sum of the weights; 1 where every
// weight is 0, as the losses then are.
export function divisorOf(graph, ops, { name, weight }) {
    return withScope(graph, `loss:${name}`, () => {
        const mean = ops.reduceMean(weight);
        return ops.select(ops.greater(mean, 0), mean, 1);
    });
}

/**
 * The value that training minimises: the mean of each loss of `losses` (its `training` values,
 * one per sample), divided by `divisor(loss)` where that gives one (else null), times its weight
 * of `lossWeights`, plus the terms that layers added (`extras`); null without either. A
 * Computation's ops.loss() emits it too (model/computation-training.js), so that a loop of one's
 * own minimises fit()'s very values.
 */
export function objectiveOf(ops, losses, lossWeights, divisor, extras) {
    let objective = null;
    losses.forEach((loss, index) => {
        const mean = ops.reduceMean(loss.training);
        const by = divisor(loss);
        const term = ops.mul(by === null ? mean : ops.div(mean, by), lossWeights[index]);
        objective = objective ? ops.add(objective, term) : term;
    });
    for (const extra of extras) {
        objective = objective === null ? extra : ops.add(objective, extra);
    }
    return objective;
}

// The optimizer's update of every trained variable on gradients given as graph inputs, emitted
// where a model with an optimizer has no losses (an import that predicts): nothing runs it, but it
// declares the optimizer's state, which a Computation's ops.update() then trains the model with
// (model/computation-training.js), and a checkpoint keeps.
function declareOptimizerState(graph, ops, optimizer, learningRateInput) {
    const trained = [...graph.variables.values()].filter((variable) => variable.trainable);
    const gradients = trained.map((variable) => ops.input(`${GRADIENT}${variable.name}`, [...variable.shape], gradientDType({ "dtype": variable.masterDType })));
    optimizerUpdate(graph, ops, optimizer, trained.map((variable) => variable.name), gradients, learningRateInput);
}

/**
 * Emits the part of a model that follows from `parts` and an optimizer (see the parts of a
 * model in index.js), and returns what the model runs: { graph, parts, optimizer, inputNames,
 * targetNames, sampleWeight, lossDivisors, train, phases, split, apply, accumulation, evaluate, predict, master, decoding, decode, prefill,
 * held, masterVariables, manyOps, metricResults, metricVariables }. `decoding` is the part of a model
 * that generates (decoding.js), `decode`, `prefill` and `held` its steps; else all four are null. Without an optimizer the model has no training step: `train` and `split`
 * are null (a model with phases, phases.js, has `phases`, a training step each, split each on several resources, and is given its optimizers as an array); without losses (an import that predicts: decision 15 of the model formats plan) it
 * has no objective, so neither, and no evaluation step: `evaluate` and `master.evaluate` are null (its optimizer's state is declared all the same, declareOptimizerState()). With `parallel` (a model on several resources), its training step is `split` (see
 * split.js), and `train` is null; otherwise `split` is. With `accumulation`, the optimizer's
 * accumulationSteps, above 1, `train` or the update step only add the gradients up, and `apply`
 * runs the optimizer on them (accumulate.js); else `apply` is null. A step's loss sums are one per loss, then
 * the sum of the weights of each loss that has them: `lossDivisors` gives its position, per loss,
 * or null (meanLosses() in feeds.js); of a training pass `trainingDivisors`, which differ where a phase has `every`: `cycle` is then above 1, and a
 * training step has `trainingSums` sums (else null), the last ones the samples each phase ran on.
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
    // The learning rate is fed in float64, so that an optimizer can use it at the precision
    // of its variables. One graph input, made where the first update asks for it.
    const learningRateInput = () => graph.inputs.get(LEARNING_RATE) ?? ops.input(LEARNING_RATE, [], "float64");
    // A model with phases (phases.js) is given one optimizer per phase, and has a training step per
    // phase in place of `train`.
    const phased = parts.phases ?? null;
    // How many batches make one update of the optimizer (accumulate.js): of every phase's alike.
    const accumulation = phased ? (optimizer ? requireOneAccumulation(optimizer) : 1) : optimizer?.accumulationSteps ?? 1;
    // Where its samples have weights, every objective's mean is divided by their mean, as a loss's.
    const phaseDivisor = () => {
        const divisor = divisorOf(graph, ops, weighted[0]);
        return { divisor, "input": "divisor:0", "value": parallel ? ops.input("divisor:0", [], divisor.dtype) : divisor };
    };
    const phases = phased && optimizer ? emitPhases(graph, ops, parts, optimizer, { sumOf, learningRateInput, parallel, accumulation, "divisor": weighted.length > 0 ? phaseDivisor() : null }) : null;
    if (optimizer && losses.length > 0 && !phased) {
        // On several resources, a share divides by the mean weight of the whole batch, which it is
        // fed: averaged by the shares' sizes, the gradients are then the whole batch's.
        const divisors = new Map(weighted.map((loss, index) => {
            const divisor = divisorOf(graph, ops, loss);
            const input = `divisor:${index}`;
            return [loss, { divisor, input, "value": parallel ? ops.input(input, [], divisor.dtype) : divisor }];
        }));
        // The value that training minimises: the weighted mean losses, plus terms from layers.
        const objective = objectiveOf(ops, losses, parts.lossWeights, (loss) => divisors.get(loss)?.value ?? null, parts.extraLosses);
        if (getDType(objective.dtype).kind !== "float") {
            throw new TypeError("The losses must be float values.");
        }

        // Gradients with respect to every read of a trainable variable, of the objective times the
        // loss scale where the optimizer scales it (loss-scale.js).
        const byVariable = variableGradients(graph, ops, withScope(graph, "optimizer", () => scaledObjective(graph, ops, optimizer, objective)));
        const accumulated = accumulation === 1 ? null : {
            "add": (names, values) => accumulate(graph, ops, names, values, batchWeight(graph, ops, losses, parallel)),
            "apply": (names) => applyAccumulated(graph, ops, optimizer, names, learningRateInput)
        };
        if (parallel) {
            split = splitTraining(graph, ops, { parts, optimizer, "losses": sumsOf("training"), "divisors": [...divisors.values()], byVariable, learningRateInput, accumulated, "gradientDType": parallel?.gradientDType ?? null, "inParts": parallel?.inParts ?? false });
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
    } else if (optimizer && !phased) {
        declareOptimizerState(graph, ops, optimizer, learningRateInput);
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
    const splits = [split, ...(phases ?? []).map((phase) => phase.split)].filter(Boolean);
    const residuals = splits.flatMap((each) => each.residuals);
    const replicated = parallel ? replicatedVariables([...splits.map((each) => each.gradients), evaluate, master?.evaluate].filter(Boolean), [...metrics.variables, ...residuals]) : null;
    const masterVariables = [...graph.variables.values()].filter((variable) => variable.masterDType !== variable.dtype);
    // With generation: a step of the decoding pass, the model outputs and then the states it
    // leaves; a prompt's inference pass with what the states start from, where it gives that, and
    // then the values held (held.js); and where values are held without a prompt's pass, those
    // values alone, of the held inputs.
    const { decoding = null } = parts;
    const heldValues = decoding?.held?.values.map((each) => each.value) ?? [];
    // Where a phase has `every` (phase-cycle.js), a phase's losses of an epoch are means over the
    // samples it ran on: counted by the host, after the step's other sums, unless the samples'
    // weights are summed anyway.
    const cycle = Math.max(1, ...(phases ?? []).map((phase) => phase.every));
    const lossDivisors = losses.map((loss) => (loss.weight === null ? null : losses.length + weighted.indexOf(loss)));
    const counted = cycle > 1 && weighted.length === 0;
    const decode = decoding === null ? null : { "fetches": [...decoding.outputs, ...decoding.states.map((state) => state.output)] };
    const prefill = decoding?.prefill ? { "fetches": [...outputs.inference, ...decoding.prefill, ...heldValues] } : null;
    const held = heldValues.length > 0 ? { "fetches": heldValues } : null;
    return {
        graph,
        parts,
        // Of a model with phases: null, and `optimizers` one per phase (null where it cannot train).
        "optimizer": phased ? null : optimizer,
        "optimizers": phased ? optimizer ?? null : null,
        phases,
        // The weights' running averages, where an optimizer keeps them (average.js), or null.
        "averages": averagesOf(graph),
        // Whether an optimizer scales its losses (loss-scale.js), which rounds cannot.
        "lossScaled": scalesLosses(graph),
        "inputNames": parts.inputNames,
        "targetNames": parts.targetNames,
        "sampleWeight": parts.sampleWeight,
        lossDivisors,
        cycle,
        "trainingDivisors": counted ? losses.map((_, position) => losses.length + phases.findIndex((phase) => phase.losses.includes(position))) : lossDivisors,
        "trainingSums": counted ? losses.length + phases.length : null,
        train,
        split,
        apply,
        accumulation,
        replicated,
        residuals,
        evaluate,
        // An output's prediction where it has one; generation (prefill, decode) reads the outputs.
        "predict": { "fetches": predictedOf(parts, "inference") },
        master,
        decoding,
        decode,
        prefill,
        held,
        masterVariables,
        // Layers of many ops, for a "many-ops" warning in model.diagnostics().
        "manyOps": layersOfManyOps(predictedOf(parts, "inference")),
        "metricResults": metrics.results,
        "metricVariables": metrics.variables
    };
}
