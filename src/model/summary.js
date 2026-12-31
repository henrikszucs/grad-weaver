// What Model.summary() gives: a model's layers with their output shapes and weights, and the
// number of its parameters; as text, a table. A model made from layers knows them from its build
// (`built.layers`, see build/index.js). One built from a saved form has no layer objects: its
// layers are found in the graph, whose nodes name theirs (their scope).

import { formatDimension, sizeOf } from "../core/graph/shape.js";
import { isBuiltInScope } from "../core/naming.js";
import { neededNodes } from "../core/runtime/step.js";
import { PASSES } from "./build/saved.js";
import { weightVariables } from "./weights.js";

const INPUT = "input:";

/** The nodes of the passes through the layers (`parts` of build/index.js), in order. */
export function passNodes({ outputs, predictions, extraLosses, trainingAssigns }) {
    const predicted = Object.values(predictions ?? {}).flatMap((list) => list ?? []).filter((value) => value !== null);
    const values = [...PASSES.flatMap((pass) => outputs[pass] ?? []), ...predicted, ...extraLosses];
    return [...neededNodes(values, trainingAssigns)].sort((a, b) => a.id - b.id);
}

// The name of the layer a node belongs to, or null: its scope, or for a model input its name.
function layerOf(node, inputNames) {
    if (node.op === "input") {
        return inputNames.includes(node.attrs.name) ? node.attrs.name.slice(INPUT.length) : null;
    }
    return node.scope === null || isBuiltInScope(node.scope) ? null : node.scope;
}

/**
 * The outputs of each layer in a pass that ends in `values` (a model's outputs of that pass), of a
 * model whose inputs are `inputNames` and whose nodes `nodes`: name -> its values that another layer
 * uses, or that are among `values`, in the graph's order. A layer that calculates nothing in the
 * pass (a Dropout layer at inference) has none.
 */
export function layerOutputs(inputNames, nodes, values) {
    const used = new Set(values);
    for (const node of neededNodes(values, [])) {
        node.inputs.filter((input) => input.node.scope !== node.scope).forEach((input) => used.add(input));
    }
    const found = new Map();
    for (const value of [...used].sort((a, b) => a.node.id - b.node.id || a.index - b.index)) {
        const name = layerOf(value.node, inputNames);
        // A layer that is a model input and calculates has outputs of its own.
        const ofInput = value.node.op === "input" && nodes.some((node) => node.scope === name);
        if (name !== null && !ofInput) {
            found.set(name, [...found.get(name) ?? [], value]);
        }
    }
    return found;
}

/**
 * The layers of a model without layer objects, as `built.layers` has them, their `type` null: the
 * inputs, and every layer that calculates. A layer's outputs are those of layerOutputs(), in the
 * first pass that has any (a Dropout layer calculates in the training pass alone).
 */
export function layersInGraph({ parts }, nodes) {
    const shapes = new Map();
    for (const node of nodes) {
        const name = layerOf(node, parts.inputNames);
        if (name !== null && !shapes.has(name)) {
            shapes.set(name, []);
        }
    }
    for (const pass of PASSES) {
        for (const [name, values] of layerOutputs(parts.inputNames, nodes, parts.outputs[pass] ?? [])) {
            if (shapes.get(name).length === 0) {
                shapes.set(name, values.map((value) => value.shape));
            }
        }
    }
    return [...shapes].map(([name, list]) => ({ name, "type": null, "shapes": list }));
}

// Rows of cells as lines of text, each column as wide as its widest cell, the last to the right.
function tableOf(rows) {
    const widths = rows[0].map((_, column) => Math.max(...rows.map((row) => row[column].length)));
    const lines = rows.map((row) => row.map((cell, column) => (column === row.length - 1 ? cell.padStart(widths[column]) : cell.padEnd(widths[column]))).join("  "));
    return [lines[0], "-".repeat(lines[0].length), ...lines.slice(1)];
}

const countOf = (weights) => weights.reduce((sum, { shape }) => sum + sizeOf(shape), 0);
const format = (count) => count.toLocaleString("en-US");

class Summary {
    constructor(layers, weights) {
        this.layers = layers;
        this.parameters = countOf(weights);
        this.trainableParameters = countOf(weights.filter(({ trainable }) => trainable));
    }

    toString() {
        const typed = this.layers.some(({ type }) => type !== null);
        const row = (name, type, output, parameters) => [name, ...(typed ? [type] : []), output, parameters];
        const rows = this.layers.map(({ name, type, outputShapes, parameters }) => row(name, type ?? "", outputShapes.map((shape) => `[${shape.join(", ")}]`).join(", "), format(parameters)));
        const { parameters, trainableParameters } = this;
        return [
            ...tableOf([row("Layer", "Type", "Output", "Parameters"), ...rows]),
            "",
            `Parameters: ${format(parameters)} (${format(trainableParameters)} trainable, ${format(parameters - trainableParameters)} not trainable)`
        ].join("\n");
    }
}

/**
 * The summary of a model (see Summary in src/types/model.d.ts), from what model/build made of it.
 * A weight that several layers use is listed with the first of them, and counts once.
 */
export function summaryOf(built) {
    const nodes = passNodes(built.parts);
    // Of a model with phases, a weight is trained where a phase names it.
    const inPhases = built.parts.phases ? new Set(built.parts.phases.flatMap((phase) => phase.variables)) : null;
    const weights = new Map([...weightVariables(built)].map(([name, weight]) => [name, { ...weight, "trainable": weight.trainable && (inPhases?.has(name) ?? true) }]));
    const byLayer = new Map();
    const listed = new Set();
    for (const node of nodes) {
        const name = node.attrs.variable;
        if ((node.op === "read" || node.op === "assign") && weights.has(name) && !listed.has(name)) {
            listed.add(name);
            const { shape, dtype, trainable } = weights.get(name);
            byLayer.set(node.scope, [...byLayer.get(node.scope) ?? [], { name, "shape": [...shape], dtype, trainable }]);
        }
    }
    const layers = (built.layers ?? layersInGraph(built, nodes)).map(({ name, type, shapes }) => {
        const own = byLayer.get(name) ?? [];
        return { name, type, "outputShapes": shapes.map((shape) => shape.map(formatDimension)), "parameters": countOf(own), "weights": own };
    });
    return new Summary(layers, [...weights.values()]);
}
