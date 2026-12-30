// What a Computation that trains a model reads of it (ops/eager/; docs/plans/done/2026-12-30-training-loops-over-models.md),
// besides its prediction pass (computation-side.js): its training pass, the weights its optimizer
// trains, the parts of fit()'s objective and the objective's own arithmetic (build/finish.js), and
// the optimizer's update emitted into the call's graph, its state the model's, under the names
// that the call gives the model's variables ("<place>/<name>").

import { sameShape } from "../core/graph/shape.js";
import { neededNodes } from "../core/runtime/step.js";
import { divisorOf, objectiveOf, optimizerUpdate, RANDOM_STEP } from "./build/index.js";
import { weightVariables } from "./weights.js";

const INPUT = "input:";
// Per model (`built`): its training pass, its trained weights, the parts of its objective.
const passes = new WeakMap();
const trained = new WeakMap();
const objectives = new WeakMap();

const cached = (map, built, make) => {
    if (!map.has(built)) {
        map.set(built, make(built));
    }
    return map.get(built);
};

/** The part of a model's side (computation-side.js) for training it: `built` and `runner` are its own. */
export function trainingSide(built, runner) {
    return {
        "trainingPass": () => cached(passes, built, trainingPassOf),
        "trainedWeights": () => cached(trained, built, trainedWeightsOf),
        "objectiveParts": () => cached(objectives, built, objectivePartsOf),
        "objective": (graph, ops, losses, extras) => objectiveIn(built, graph, ops, losses, extras),
        "refusesUpdate": () => refusalOf(built, runner),
        "update": (graph, ops, place, names, gradients, learningRate) => emitUpdate(built, graph, ops, place, names, gradients, learningRate),
        "countStep": () => runner.countStep()
    };
}

/**
 * The training pass, as fit() runs it ({ graph, nodes, inputs, fetches, random } as a prediction
 * pass, computation-side.js): the nodes of its outputs (`fetches`, as its losses read them), of the
 * terms its layers add to the objective (`extras`), and of what its layers assign (`assigns`:
 * [{ variable, value }], batch normalization's moving statistics); `accumulate`, the graph's sums.
 */
function trainingPassOf(built) {
    const { graph, parts } = built;
    const assigns = parts.trainingAssigns.map((node) => ({ "variable": node.attrs.variable, "value": node.inputs[0] }));
    const fetches = parts.outputs.training;
    const needed = neededNodes([...fetches, ...parts.extraLosses, ...assigns.map(({ value }) => value)], []);
    const inputs = built.inputNames.map((name) => {
        const input = graph.inputs.get(name);
        return { "name": name.slice(INPUT.length), input, "needed": needed.has(input.node) };
    });
    const others = [...needed].filter((node) => node.op === "input" && !built.inputNames.includes(node.attrs.name));
    const unknown = others.find((node) => node.attrs.name !== RANDOM_STEP);
    if (unknown !== undefined) {
        throw new Error(`The training pass of this model reads the graph input "${unknown.attrs.name}", which a Computation does not feed.`);
    }
    const nodes = [...needed].filter((node) => node.op !== "input").sort((a, b) => a.id - b.id);
    const random = others.length > 0 ? others[0].outputs[0] : null;
    return { graph, nodes, inputs, fetches, "extras": parts.extraLosses, assigns, random, "accumulate": graph.accumulate ?? null };
}

/**
 * The weights that the optimizer trains, as getWeights() names and orders them: [{ name, variable,
 * first }], `first` the id of the model's first read of it (Infinity for none), by which fit()'s
 * update orders them.
 */
function trainedWeightsOf(built) {
    const first = new Map();
    for (const node of built.graph.nodes) {
        if (node.op === "read" && !first.has(node.attrs.variable)) {
            first.set(node.attrs.variable, node.id);
        }
    }
    return [...weightVariables(built)]
        .filter(([, variable]) => variable.trainable)
        .map(([name, variable]) => ({ name, variable, "first": first.get(name) ?? Infinity }));
}

/**
 * What fit()'s objective takes besides a training pass, or null for a model with phases, whose
 * objectives are per phase: { losses: [{ name, training, weight }] (each sample's loss, and what the
 * samples weigh in its mean, values of the model's graph), targets (the graph inputs of the
 * targets, one per output), sampleWeight (that of the samples' weights, or null), nodes (those of
 * the losses, in the graph's order) }.
 */
function objectivePartsOf(built) {
    const { graph, parts } = built;
    if (parts.phases) {
        return null;
    }
    const losses = parts.losses.map(({ name, training, weight }) => ({ name, training, weight }));
    const values = losses.flatMap((loss) => (loss.weight === null ? [loss.training] : [loss.training, loss.weight]));
    const nodes = [...neededNodes(values, [])].filter((node) => node.op !== "input").sort((a, b) => a.id - b.id);
    return {
        losses,
        "targets": built.targetNames.map((name) => graph.inputs.get(name)),
        "sampleWeight": built.sampleWeight === null ? null : graph.inputs.get(built.sampleWeight),
        nodes
    };
}

// fit()'s objective in the call's graph, from `losses` ([{ name, training, weight }], values of the
// call) and the training pass's `extras`: its very ops, so its very values. Null without either.
function objectiveIn(built, graph, ops, losses, extras) {
    const divisors = new Map(losses.filter((loss) => loss.weight !== null).map((loss) => [loss, divisorOf(graph, ops, loss)]));
    return objectiveOf(ops, losses, built.parts.lossWeights, (loss) => divisors.get(loss) ?? null, extras);
}

// Why ops.update() cannot train this model, or null where it can.
function refusalOf(built, runner) {
    if (built.parts.phases) {
        return "this model trains in phases, each with an optimizer of its own, which a loop of one's own does not update yet: fit() trains it.";
    }
    if (!built.optimizer) {
        return "this model has no optimizer. Create it with one, or import it with one: gw.model.import(source, { \"optimizer\": new gw.optimizers.Adam() }).";
    }
    if (built.accumulation > 1) {
        return `its optimizer adds the gradients of ${built.accumulation} batches up before an update ("accumulationSteps"), which a loop of one's own does not yet: add them up in the call, or give the optimizer no "accumulationSteps".`;
    }
    if (built.lossScaled) {
        return "its optimizer scales the loss (\"lossScale\", as it does where the training pass calculates in float16), which a loop of one's own does not yet: train in bfloat16, or give the optimizer \"lossScale\": false.";
    }
    if (runner.resources.length > 1) {
        return `this model runs on ${runner.resources.length} resources, whose copies of the weights a loop of one's own does not update yet: create it on one.`;
    }
    return null;
}

// The name in the call's graph of a variable that the optimizer's update declares for the model
// in `place`: the model's own name, with the call's prefix. An optimizer names a weight's state
// after the weight, "optimizer/<weight>/<slot>", here "optimizer/<place>/<name>/<slot>".
const renamer = (place) => (name) => {
    const slot = `optimizer/${place}/`;
    if (name.startsWith(slot)) {
        return `${place}/optimizer/${name.slice(slot.length)}`;
    }
    return name.startsWith(`${place}/`) ? name : `${place}/${name}`;
};

/**
 * Emits the model's optimizer update into `graph`, the call's, as fit() emits it (build/scope.js):
 * of the variables `names` (the call's, "<place>/<name>", in the order of their first reads, fit()'s) by
 * `gradients`, at `learningRate`, a value of the call. Its state is declared under the model's own
 * names with the call's prefix, each checked against the model's. Returns { assigns, declared }:
 * its "assign" nodes, and the names of the variables it declared.
 */
function emitUpdate(built, graph, ops, place, names, gradients, learningRate) {
    const before = new Set(graph.variables.keys());
    const previous = graph.variableName;
    graph.variableName = renamer(place);
    let assigns;
    try {
        assigns = optimizerUpdate(graph, ops, built.optimizer, names, gradients, () => learningRate);
    } finally {
        graph.variableName = previous;
    }
    const declared = [...graph.variables.keys()].filter((name) => !before.has(name));
    for (const name of declared) {
        const variable = graph.getVariable(name);
        const own = name.startsWith(`${place}/`) ? built.graph.variables.get(name.slice(`${place}/`.length)) : undefined;
        if (own === undefined || !sameShape(own.shape, variable.shape) || own.dtype !== variable.dtype || own.masterDType !== variable.masterDType) {
            throw new TypeError(`ops.update(): the optimizer keeps "${name.slice(name.indexOf("/") + 1)}" for the update, which this model does not hold as it is: a model keeps the optimizer's state of the weights that fit() trains, those its losses reach. Leave the gradients of the others out.`);
        }
    }
    return { assigns, declared };
}
