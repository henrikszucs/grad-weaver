// The phases of a model: several training steps in one graph, each with objectives, an optimizer
// and the variables it trains (a GAN's discriminator and generator), run in turn on every batch.
// The checks of model.create()'s `phases`; the objectives as losses of the model's parts; and
// each phase's training step, which finishModel() (finish.js) emits with these.
//
// In a model's parts (index.js), a model with phases has targets only for the outputs its metrics
// measure; its `losses` are the objectives of all phases, in order, `lossWeights` their weights,
// and `phases` is [{ name, losses: positions in `losses`, variables: the names it trains, every:
// where it is above 1 }].
// With `sampleWeights`, every objective's value of a sample is multiplied by the sample's weight,
// and its mean is the weighted mean, the sum over the sum of the weights (a loss's rule,
// losses-metrics.js): each objective's `weight` is the samples' weights.

import { gradients } from "../../core/compiler/autodiff.js";
import { getDType } from "../../core/dtype/index.js";
import { BATCH } from "../../core/graph/batch.js";
import { formatShape } from "../../core/graph/shape.js";
import { requireOptions } from "../../core/options.js";
import { sourceReference } from "../../layers/layer.js";
import { Optimizer } from "../../optimizers/index.js";
import { accumulate, applyAccumulated, batchWeight } from "./accumulate.js";
import { scaledObjective } from "./loss-scale.js";
import { optimizerUpdate, withScope } from "./scope.js";
import { splitTraining } from "./split.js";

// The graph input that a training step is fed the weight of the objective at `position` (among the
// model's losses) with, in float64: fed, not a constant of the graph, so that it can change
// while the model trains (Model.setObjectiveWeights()) and the steps stay as they were compiled.
export const objectiveWeightInput = (position) => `objective:weight:${position}`;

const hasControl = (text) => [...text].some((character) => character.charCodeAt(0) < 32);

/**
 * The option `phases` of model.create(), checked: [{ name, objectives (as references), weights,
 * trains, optimizer, every }].
 */
export function checkPhases(phases) {
    if (!Array.isArray(phases) || phases.length === 0) {
        throw new TypeError("model.create(): \"phases\" must be a non-empty array of { name, objectives, trains, optimizer }.");
    }
    const names = new Set();
    const checked = phases.map((phase, index) => {
        const { name, objectives, objectiveWeights, trains, optimizer, every = 1 } = requireOptions(phase, ["name", "objectives", "objectiveWeights", "trains", "optimizer", "every"], `Phase ${index} of model.create()`);
        if (typeof name !== "string" || name === "" || name.includes("/") || hasControl(name) || names.has(name)) {
            throw new TypeError(`model.create(): phase ${index} needs a "name" of its own, without "/" and control characters.`);
        }
        names.add(name);
        if (!Array.isArray(objectives) || objectives.length === 0 || !objectives.every((objective) => sourceReference(objective))) {
            throw new TypeError(`model.create(): the "objectives" of phase "${name}" must be a non-empty array of layers or layer.output(index).`);
        }
        const weights = objectiveWeights ?? objectives.map(() => 1);
        if (!Array.isArray(weights) || weights.length !== objectives.length || !weights.every(Number.isFinite)) {
            throw new TypeError(`model.create(): the "objectiveWeights" of phase "${name}" need one number per objective (${objectives.length}).`);
        }
        if (typeof trains !== "function") {
            throw new TypeError(`model.create(): the "trains" of phase "${name}" must be a function of a variable's name ("<layer name>/<variable name>") that says whether the phase trains it.`);
        }
        if (!(optimizer instanceof Optimizer)) {
            throw new TypeError(`model.create(): phase "${name}" needs an "optimizer", e.g. new gw.optimizers.Adam().`);
        }
        if (!Number.isInteger(every) || every < 1) {
            throw new TypeError(`model.create(): the "every" of phase "${name}" must be a whole number above 0: how many of a cycle's batches the phase runs on.`);
        }
        return { name, "objectives": objectives.map(sourceReference), weights, trains, optimizer, every };
    });
    requireOneAccumulation(checked.map((phase) => phase.optimizer));
    return checked;
}

/**
 * Throws unless the optimizers of a model's phases add up the gradients of the same number of
 * batches (`accumulationSteps`): the phases run in turn on every batch, and update together.
 * Returns that number.
 */
export function requireOneAccumulation(optimizers) {
    const steps = optimizers.map((optimizer) => optimizer.accumulationSteps ?? 1);
    if (steps.some((each) => each !== steps[0])) {
        throw new TypeError(`The optimizers of a model's phases need the same "accumulationSteps", but have ${steps.join(", ")}: the phases update together.`);
    }
    return steps[0];
}

// An objective's value of a pass as one float per sample, [batch]: as it is, or its mean over
// the dimensions after the batch.
function perSample(graph, ops, name, value) {
    if (value.shape[0] !== BATCH || getDType(value.dtype).kind !== "float") {
        throw new TypeError(`An objective of phase "${name.split(":")[0]}" must be floats with the batch dimension first, one value or more per sample, but it is ${formatShape(value.shape)} of ${value.dtype}.`);
    }
    return value.shape.length === 1 ? value : withScope(graph, `loss:${name}`, () => ops.reduceMean(value, value.shape.slice(1).map((_, axis) => axis + 1)));
}

/**
 * The parts of a new model's phases (`phases`: checkPhases()'s) from the objectives' values of
 * each pass (`passes`: { training, inference, master }, each the values of all phases'
 * objectives in order, master null without master weights) and the graph's variables:
 * { losses, lossWeights, phases } as a model's parts hold them. `sampleWeight`: the samples'
 * weights ([batch], float32), or null.
 */
export function phaseParts(graph, ops, phases, passes, sampleWeight = null) {
    const losses = [];
    const described = [];
    const taken = new Map();
    const weighed = (lossName, value) => (value === null || sampleWeight === null ? value : withScope(graph, `loss:${lossName}`, () => ops.mul(value, sampleWeight)));
    for (const { name, objectives, trains, every } of phases) {
        const positions = objectives.map((_, index) => {
            const position = losses.length;
            const lossName = `${name}:${index}`;
            losses.push({
                "name": lossName,
                "training": weighed(lossName, perSample(graph, ops, lossName, passes.training[position])),
                "inference": weighed(lossName, perSample(graph, ops, lossName, passes.inference[position])),
                "master": weighed(lossName, passes.master === null ? null : perSample(graph, ops, lossName, passes.master[position])),
                "weight": sampleWeight
            });
            return position;
        });
        const variables = [...graph.variables.keys()].filter((variable) => trains(variable) === true);
        for (const variable of variables) {
            if (taken.has(variable)) {
                throw new Error(`model.create(): variable "${variable}" is trained by the phases "${taken.get(variable)}" and "${name}"; a variable belongs to one phase.`);
            }
            taken.set(variable, name);
        }
        // `every` only where it is not 1 (phase-cycle.js): a saved model without it is as before.
        described.push({ name, "losses": positions, variables, ...(every > 1 ? { every } : {}) });
    }
    return { losses, "lossWeights": phases.flatMap((phase) => phase.weights), "phases": described };
}

/**
 * The gradients of `objective` by trainable variable, of those `wanted(name)` says (default: all):
 * a Map name -> gradient. A variable read in several places (a shared layer) gets the sum.
 */
export function variableGradients(graph, ops, objective, wanted = () => true) {
    const reads = graph.nodes.filter((node) => node.op === "read" && node.id < objective.node.id && graph.getVariable(node.attrs.variable).trainable && wanted(node.attrs.variable));
    const readGradients = gradients(graph, ops, objective, reads.map((node) => node.outputs[0]));
    const byVariable = new Map();
    reads.forEach((node, index) => {
        const gradient = readGradients[index];
        if (gradient) {
            const previous = byVariable.get(node.attrs.variable);
            byVariable.set(node.attrs.variable, previous ? ops.add(previous, gradient) : gradient);
        }
    });
    return byVariable;
}

// The name an optimizer's variable gets in a phase: each phase's optimizer keeps a state of its own.
const stateName = (phase) => (name) => (name.startsWith("optimizer/") ? `optimizer/phase:${phase}/${name.slice("optimizer/".length)}` : `phase:${phase}/${name}`);

/**
 * Emits the training step of each phase of a model's `parts`, with its optimizer (`optimizers`,
 * in the phases' order): [{ name, every, losses, positions, weightAt, optimizer, train, split, apply }]. A phase minimises its
 * objectives' means, each times its weight (a graph input, objectiveWeightInput()), plus the terms layers added; the gradient is taken for its variables
 * alone, and of the training pass's assignments (BatchNormalization's averages) it makes those
 * of its variables; the metrics count in the step of the first phase that runs on every batch
 * (the first, without `every`), which sees the weights before any update of the batch that
 * follows it. `train` is { fetches, assigns }; with `parallel` (several resources)
 * it is null and `split` the phase's own split step (split.js); with `accumulation` above 1 the
 * step adds the gradients up and `apply` runs the optimizer (accumulate.js). `sumOf(loss,
 * values)` is the loss sum a step fetches. Where the samples have weights, `divisor` is what
 * every objective's mean is divided by ({ divisor, input, value }, finish.js), a step fetches the
 * sums of the weights after its loss sums, and `weightAt` is where the first of them is among its
 * fetches (else null); `positions` says where each of a step's sums goes among the model's.
 */
export function emitPhases(graph, ops, parts, optimizers, { sumOf, learningRateInput, parallel = false, accumulation = 1, divisor = null }) {
    // Inputs of the model, not of a layer; an objective's weight in the dtype of its mean.
    const weights = withScope(graph, null, () => parts.losses.map((_, position) => ops.input(objectiveWeightInput(position), [], "float64")));
    // Every phase's objective and gradients first, then the updates, whose reads are not the passes'.
    const prepared = parts.phases.map((phase, index) => {
        let objective = null;
        for (const position of phase.losses) {
            const mean = ops.reduceMean(parts.losses[position].training);
            const scaled = divisor === null ? mean : ops.div(mean, divisor.value);
            const term = ops.mul(scaled, ops.cast(weights[position], scaled.dtype));
            objective = objective ? ops.add(objective, term) : term;
        }
        for (const extra of parts.extraLosses) {
            objective = ops.add(objective, extra);
        }
        const trains = new Set(phase.variables);
        // Times the loss scale where the phase's optimizer scales it (loss-scale.js), its own.
        graph.variableName = stateName(phase.name);
        try {
            objective = withScope(graph, "optimizer", () => scaledObjective(graph, ops, optimizers[index], objective));
        } finally {
            graph.variableName = null;
        }
        const byVariable = variableGradients(graph, ops, objective, (name) => trains.has(name));
        if (byVariable.size === 0) {
            throw new Error(`Phase "${phase.name}" trains nothing: none of its objectives depends on a trainable variable that its "trains" names.`);
        }
        return { phase, trains, byVariable };
    });
    // A cycle is as many batches as the largest `every` (phase-cycle.js); that phase runs on all.
    const cycle = Math.max(...parts.phases.map((phase) => phase.every ?? 1));
    const counting = parts.phases.findIndex((phase) => (phase.every ?? 1) === cycle);
    return prepared.map(({ phase, trains, byVariable }, index) => {
        const trained = [...byVariable.keys()];
        const optimizer = optimizers[index];
        const own = phase.losses.map((position) => parts.losses[position]);
        const weighted = own.filter((loss) => loss.weight !== null);
        const losses = [...own.map((loss) => sumOf(loss, loss.training)), ...weighted.map((loss) => sumOf(loss, loss.weight))];
        // As lossDivisors (finish.js): the weights' sums follow all the losses' sums.
        const positions = [...phase.losses, ...(weighted.length > 0 ? phase.losses.map((position) => parts.losses.length + position) : [])];
        // What a phase's step takes of the model's parts, as a model's own step does (split.js).
        const taken = {
            "trainingAssigns": parts.trainingAssigns.filter((node) => trains.has(node.attrs.variable)),
            "metrics": { "updates": { "training": index === counting ? parts.metrics.updates.training : [] } }
        };
        const accumulated = accumulation === 1 ? null : {
            // A batch weighs its samples, or the sum of their weights (in every objective the same).
            "add": (names, values) => accumulate(graph, ops, names, values, batchWeight(graph, ops, weighted.slice(0, 1), parallel || weighted.length === 0)),
            "apply": (names) => applyAccumulated(graph, ops, optimizer, names, learningRateInput)
        };
        const step = { "name": phase.name, "every": phase.every ?? 1, "losses": phase.losses, positions, "weightAt": weighted.length > 0 ? own.length : null, optimizer, "train": null, "split": null, "apply": null };
        graph.variableName = stateName(phase.name);
        try {
            if (parallel) {
                step.split = splitTraining(graph, ops, { "parts": taken, optimizer, losses, "divisors": divisor === null ? [] : [divisor], byVariable, learningRateInput, accumulated, "gradientDType": parallel?.gradientDType ?? null, "inParts": parallel?.inParts ?? false });
                step.apply = step.split.apply;
            } else {
                const gradients = trained.map((name) => byVariable.get(name));
                const updates = accumulated ? accumulated.add(trained, gradients) : optimizerUpdate(graph, ops, optimizer, trained, gradients, learningRateInput);
                step.train = { "fetches": losses, "assigns": [...taken.trainingAssigns, ...taken.metrics.updates.training, ...updates] };
                step.apply = accumulated ? accumulated.apply(trained) : null;
            }
        } finally {
            graph.variableName = null;
        }
        return step;
    });
}
