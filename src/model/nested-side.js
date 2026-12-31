// What a Nested layer (layers/nested/; docs/plans/2026-12-31-nested-models.md) reads of the model it
// holds: its passes, as nodes of its graph, ended where the layer's `outputs` cut it (the layers
// found by their scopes, as summary() finds them); the weights those read, each with whether it
// could train; its layers as summary() lists them; and their values as kept, read in the model's
// call queue a group at a time, for the model that holds the layer to start from.

import { getDType } from "../core/dtype/index.js";
import { neededNodes } from "../core/runtime/step.js";
import { RANDOM_STEP } from "./build/index.js";
import { layerOutputs, layersInGraph, passNodes } from "./summary.js";
import { copiesOf, groupsOf } from "./values.js";

// The symbol a model implements this side under, for model.js.
export { NESTED_SIDE } from "../layers/nested/index.js";

const INPUT = "input:";
const PASSES = ["training", "inference", "master"];
// Per model (`built`): its plans, by the layers they end at ("" for the model's outputs).
const plans = new WeakMap();

/**
 * The side of `model` ({ built, runner, queue }: its parts) that a Nested layer (`layer`, for the
 * messages) reads. Throws where the model was disposed.
 */
export function nestedSide(model, { built, runner, queue }, layer) {
    if (queue.disposed) {
        throw new TypeError(`Layer "${layer.name}" holds a model that was disposed: a Nested layer holds a model while the model that holds the layer is created.`);
    }
    return Object.freeze({
        model,
        // The plan of its passes ended at the layers `outputs` (null for its outputs).
        "plan": (outputs) => planOf(built, outputs, layer),
        // Reads the values of the weights `names` as kept, in its call queue: place(name, values).
        "read": (names, place) => readKept({ built, runner, queue }, names, place, layer)
    });
}

/**
 * The model's passes ended at the layers `outputs` (null for the model's outputs), as a Nested
 * layer copies them: { inputs, passes, weights, rows }.
 * - inputs:  per model input { name, value (its graph input), needed (whether a pass reads it) }
 * - passes:  { training, inference, master (null without master weights) }, each { nodes (but the
 *            inputs, in the graph's order), ends (the values the layer gives) }; the training pass
 *            also { assigns: [{ variable, value, scope }] (batch normalization's averages), extras
 *            (the terms its layers add to the objective) }, of the layers it goes through
 * - random:  the graph input RANDOM_STEP, or null where the model draws no random numbers
 * - accumulate: the graph's `accumulate` (build/index.js)
 * - weights: the variables the passes read or assign, in the graph's order, each { variable,
 *            trains (whether the model trains it), couldTrain }: a float weight that the model
 *            trains, or that freezing a layer froze; never its training pass's state (what it
 *            assigns), integers, or a quantized weight's codes and scale
 * - rows:    the layers the passes go through, as the model's summary() lists them, but its inputs:
 *            { name, type, shapes, prefix, inner, layer }
 */
function planOf(built, outputs, layer) {
    const key = outputs === null ? "" : JSON.stringify(outputs);
    const made = plans.get(built) ?? new Map();
    plans.set(built, made);
    if (!made.has(key)) {
        made.set(key, makePlan(built, outputs, layer));
    }
    return made.get(key);
}

function makePlan(built, outputs, layer) {
    const { graph, parts } = built;
    const all = passNodes(parts);
    const rows = rowsOf(built, all);
    const ends = endsOf(built, all, rows, outputs, layer);
    const passes = Object.fromEntries(PASSES.map((pass) => [pass, ends[pass] === null ? null : passOf(built, pass, ends[pass])]));
    const read = new Set(PASSES.flatMap((pass) => passes[pass]?.read ?? []));
    const inputNames = new Set(PASSES.flatMap((pass) => passes[pass]?.inputs ?? []));
    for (const name of inputNames) {
        if (name !== RANDOM_STEP && !parts.inputNames.includes(name)) {
            throw new Error(`Layer "${layer.name}": the passes of the model it holds read the graph input "${name}", which a Nested layer does not feed.`);
        }
    }
    const inputs = parts.inputNames.map((name) => ({ "name": name.slice(INPUT.length), "value": graph.inputs.get(name), "needed": inputNames.has(name) }));
    const scopes = new Set(PASSES.flatMap((pass) => passes[pass]?.nodes.map((node) => node.scope) ?? []));
    return {
        inputs,
        passes,
        "random": inputNames.has(RANDOM_STEP) ? graph.inputs.get(RANDOM_STEP) : null,
        // What its products' sums are added up in (its compile option `accumulate`), or null.
        "accumulate": graph.accumulate,
        "weights": weightsOf(built, read),
        "rows": rows.filter((row) => scopes.has(row.name))
    };
}

// The layers of the model as its summary() lists them, but its inputs (whose values a Nested
// layer is given), each with what importWeights() reads of them.
function rowsOf(built, nodes) {
    const inputs = new Set(built.parts.inputNames.map((name) => name.slice(INPUT.length)));
    return (built.layers ?? layersInGraph(built, nodes))
        .filter((row) => !inputs.has(row.name) || nodes.some((node) => node.scope === row.name))
        .map(({ name, type, shapes, prefix, inner, layer }) => ({ name, type, shapes, "prefix": prefix ?? name, "inner": inner ?? [], layer }));
}

/**
 * The values each pass ends in: the model's outputs, or with `outputs` the outputs of the layers it
 * names, in that order (layerOutputs()); the same number and shapes in each pass.
 */
function endsOf(built, nodes, rows, outputs, layer) {
    const { parts } = built;
    const ends = Object.fromEntries(PASSES.map((pass) => [pass, parts.outputs[pass] ?? null]));
    if (outputs === null) {
        return ends;
    }
    const known = rows.map((row) => row.name);
    for (const pass of PASSES.filter((each) => ends[each] !== null)) {
        const found = layerOutputs(parts.inputNames, nodes, ends[pass]);
        ends[pass] = outputs.flatMap((name) => {
            if (!found.has(name)) {
                throw known.includes(name)
                    ? new RangeError(`Layer "${layer.name}": layer "${name}" of the model it holds calculates nothing in its ${pass} pass (as a Dropout layer at inference), so it cannot end the model there. Name the layer before it.`)
                    : new RangeError(`Layer "${layer.name}": the model it holds has no layer named "${name}". Its layers, as its summary() lists them: ${known.map((each) => `"${each}"`).join(", ")}.`);
            }
            return found.get(name);
        });
    }
    // The master pass calculates with the masters, which may give other dtypes.
    const differs = PASSES.find((pass) => ends[pass] !== null && (ends[pass].length !== ends.inference.length
        || (pass === "training" && ends[pass].some((value, index) => value.dtype !== ends.inference[index].dtype))));
    if (differs !== undefined) {
        throw new RangeError(`Layer "${layer.name}": the layers named in "outputs" give other values in the ${differs} pass of the model it holds than in its inference pass. Name layers whose outputs each pass has.`);
    }
    return ends;
}

// A pass that ends in `ends`: its nodes, and the names of the variables and graph inputs they read.
// The training pass also has what its layers before the ends assign and add to the objective.
function passOf({ parts }, pass, ends) {
    const ending = neededNodes(ends, []);
    const layers = new Set([...ending].map((node) => node.scope));
    const assigns = pass !== "training" ? [] : parts.trainingAssigns
        .filter((node) => layers.has(node.scope))
        .map((node) => ({ "variable": node.attrs.variable, "value": node.inputs[0], "scope": node.scope }));
    const extras = pass !== "training" ? [] : parts.extraLosses.filter((value) => layers.has(value.node.scope));
    const needed = neededNodes([...ends, ...extras, ...assigns.map(({ value }) => value)], []);
    return {
        "nodes": [...needed].filter((node) => node.op !== "input").sort((a, b) => a.id - b.id),
        ends,
        assigns,
        extras,
        "read": [...needed].filter((node) => node.op === "read").map((node) => node.attrs.variable).concat(assigns.map(({ variable }) => variable)),
        "inputs": [...needed].filter((node) => node.op === "input").map((node) => node.attrs.name)
    };
}

// The weights `read` (names), in the graph's order, each with whether it could train (planOf()).
function weightsOf({ graph, parts, frozen }, read) {
    const assigned = new Set(parts.trainingAssigns.map((node) => node.attrs.variable));
    const scales = new Set(graph.nodes.filter((node) => node.op === "dequantize" && node.inputs[1].node.op === "read").map((node) => node.inputs[1].node.attrs.variable));
    return [...graph.variables.values()].filter(({ name }) => read.has(name)).map((variable) => ({
        variable,
        "trains": variable.trainable,
        "couldTrain": (variable.trainable || frozen?.has(variable.name) === true) && getDType(variable.masterDType).kind === "float"
            && !assigned.has(variable.name) && !scales.has(variable.name)
    }));
}

/**
 * Reads the weights `names` as the model keeps them (masters unrounded), a group at a time, in the
 * model's call queue (after the calls made on it before): place(name, values), which may return
 * a Promise.
 */
async function readKept({ built, runner, queue }, names, place, layer) {
    const disposed = () => new Error(`Layer "${layer.name}" holds a model that was disposed before its weights were copied: dispose it once the model that holds the layer is created.`);
    if (queue.disposed) {
        throw disposed();
    }
    try {
        await queue.enqueue(async () => {
            for (const group of groupsOf(built.graph, names)) {
                const values = await copiesOf(runner.variables, group);
                for (const [index, name] of group.entries()) {
                    await place(name, values[index]);
                }
            }
        });
    } catch (error) {
        throw queue.disposed ? disposed() : error;
    }
}
