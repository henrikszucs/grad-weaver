// The phases of a model: several training steps in one graph, each with objectives, an optimizer
// and the variables it trains (a GAN's discriminator and generator), run in turn on every batch.
// The checks of model.create()'s `phases`; the objectives as losses of the model's parts; and
// each phase's training step, which finishModel() (finish.js) emits with these.
//
// In a model's parts (index.js), a model with phases has no targets and no metrics; its `losses`
// are the objectives of all phases, in order, `lossWeights` their weights, and
// `phases` is [{ name, losses: positions in `losses`, variables: the names it trains }].

import { gradients } from "../../core/compiler/autodiff.js";
import { getDType } from "../../core/dtype/index.js";
import { BATCH } from "../../core/graph/batch.js";
import { formatShape } from "../../core/graph/shape.js";
import { requireOptions } from "../../core/options.js";
import { sourceReference } from "../../layers/layer.js";
import { Optimizer } from "../../optimizers/index.js";
import { optimizerUpdate, withScope } from "./scope.js";

const hasControl = (text) => [...text].some((character) => character.charCodeAt(0) < 32);

/**
 * The option `phases` of model.create(), checked: [{ name, objectives (as references), weights,
 * trains, optimizer }].
 */
export function checkPhases(phases) {
    if (!Array.isArray(phases) || phases.length === 0) {
        throw new TypeError("model.create(): \"phases\" must be a non-empty array of { name, objectives, trains, optimizer }.");
    }
    const names = new Set();
    return phases.map((phase, index) => {
        const { name, objectives, objectiveWeights, trains, optimizer } = requireOptions(phase, ["name", "objectives", "objectiveWeights", "trains", "optimizer"], `Phase ${index} of model.create()`);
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
        if ((optimizer.accumulationSteps ?? 1) !== 1) {
            throw new TypeError(`model.create(): phase "${name}": a model with phases cannot accumulate gradients yet; give its optimizers no "accumulationSteps".`);
        }
        return { name, "objectives": objectives.map(sourceReference), weights, trains, optimizer };
    });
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
 * { losses, lossWeights, phases } as a model's parts hold them.
 */
export function phaseParts(graph, ops, phases, passes) {
    const losses = [];
    const described = [];
    const taken = new Map();
    for (const { name, objectives, trains } of phases) {
        const positions = objectives.map((_, index) => {
            const position = losses.length;
            const lossName = `${name}:${index}`;
            losses.push({
                "name": lossName,
                "training": perSample(graph, ops, lossName, passes.training[position]),
                "inference": perSample(graph, ops, lossName, passes.inference[position]),
                "master": passes.master === null ? null : perSample(graph, ops, lossName, passes.master[position]),
                "weight": null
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
        described.push({ name, "losses": positions, variables });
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
 * in the phases' order): [{ name, losses, optimizer, train: { fetches, assigns } }]. A phase
 * minimises its objectives' weighted means plus the terms layers added; the gradient is taken for
 * its variables alone, and of the training pass's assignments (BatchNormalization's averages) it
 * makes those of its variables. `sumOf(loss, values)` is the loss sum a step fetches.
 */
export function emitPhases(graph, ops, parts, optimizers, { sumOf, learningRateInput }) {
    // Every phase's objective and gradients first, then the updates, whose reads are not the passes'.
    const prepared = parts.phases.map((phase) => {
        let objective = null;
        for (const position of phase.losses) {
            const term = ops.mul(ops.reduceMean(parts.losses[position].training), parts.lossWeights[position]);
            objective = objective ? ops.add(objective, term) : term;
        }
        for (const extra of parts.extraLosses) {
            objective = ops.add(objective, extra);
        }
        const trains = new Set(phase.variables);
        const byVariable = variableGradients(graph, ops, objective, (name) => trains.has(name));
        if (byVariable.size === 0) {
            throw new Error(`Phase "${phase.name}" trains nothing: none of its objectives depends on a trainable variable that its "trains" names.`);
        }
        return { phase, trains, byVariable };
    });
    return prepared.map(({ phase, trains, byVariable }, index) => {
        const trained = [...byVariable.keys()];
        graph.variableName = stateName(phase.name);
        let updates;
        try {
            updates = optimizerUpdate(graph, ops, optimizers[index], trained, trained.map((name) => byVariable.get(name)), learningRateInput);
        } finally {
            graph.variableName = null;
        }
        return {
            "name": phase.name,
            "losses": phase.losses,
            "optimizer": optimizers[index],
            "train": {
                "fetches": phase.losses.map((position) => sumOf(parts.losses[position], parts.losses[position].training)),
                "assigns": [...parts.trainingAssigns.filter((node) => trains.has(node.attrs.variable)), ...updates]
            }
        };
    });
}
