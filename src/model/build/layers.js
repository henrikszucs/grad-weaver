// The layers of a model before they emit any ops: their order, the checks of how they are
// connected and named, the names of their random streams, and the number of inputs a layer
// class takes. Used by build() (index.js) and the passes (forward.js).

import { Layer, layerState, TIED } from "../../layers/layer.js";

// The layer nodes that `outputs` depend on, each after the nodes that feed it and after those
// that `first(layer)` gives.
function ordered(outputs, first = () => []) {
    const order = [];
    const done = new Set();
    const onPath = new Set();
    const visit = (layer) => {
        if (done.has(layer)) {
            return;
        }
        if (onPath.has(layer)) {
            throw new Error(`The layers form a cycle through "${layer.name}".`);
        }
        const state = layerState(layer);
        if (state.sources.length === 0 && !state.input) {
            throw new Error(`Layer "${layer.name}" is not connected to anything. Connect it, or give it a "shape" to make it a model input.`);
        }
        onPath.add(layer);
        [...state.sources.map((source) => source.layer), ...first(layer)].forEach(visit);
        onPath.delete(layer);
        done.add(layer);
        order.push(layer);
    };
    outputs.forEach((output) => visit(output.layer));
    return order;
}

/**
 * The layer nodes that the outputs depend on, each after the nodes that feed it; and a layer that
 * uses another's variable (a Dense with `tiedTo`) after that layer's nodes, which declare it.
 * Rejects cycles, nodes that are neither connected nor an input, and a layer tied to one that is
 * not of the model.
 */
export function orderLayers(outputs) {
    const order = ordered(outputs);
    const tiedOf = (layer) => layerState(layer).original[TIED] ?? null;
    if (order.every((layer) => tiedOf(layer) === null)) {
        return order;
    }
    const nodesOf = (original) => order.filter((layer) => layerState(layer).original === original);
    for (const layer of order) {
        const tied = tiedOf(layer);
        if (tied !== null && nodesOf(tied).length === 0) {
            throw new Error(`Layer "${layer.name}" is tied to layer "${tied.name}", which is not a layer of this model.`);
        }
    }
    return ordered(outputs, (layer) => (tiedOf(layer) === null ? [] : nodesOf(tiedOf(layer))));
}

// Checks the layer nodes of a model (`order`): their names are unique, and the model inputs
// among them are the layers listed in "inputs", each used by an output.
export function checkLayers(order, inputs) {
    const names = new Set();
    for (const layer of order) {
        if (names.has(layer.name)) {
            throw new Error(`Two layers are named "${layer.name}". Layer names must be unique within a model.`);
        }
        names.add(layer.name);
        if (layerState(layer).input && !inputs.includes(layer)) {
            throw new Error(`Layer "${layer.name}" is a model input, but it is not listed in "inputs".`);
        }
    }
    for (const input of inputs) {
        if (!order.includes(input)) {
            throw new Error(`Input "${input.name}" is not used by any output.`);
        }
    }
}

// A layer object belongs to one model at a time: its variables live in that model's graph.
export function requireUnowned(order) {
    for (const layer of order) {
        if (layerState(layerState(layer).original).built) {
            throw new Error(`Layer "${layerState(layer).original.name}" is already part of another model. Create new layers for each model, or dispose the other model first.`);
        }
    }
}

/**
 * The names of the random streams of the layer nodes in `order`: { seedNames, streamNames }.
 * - seedNames:   original layer -> the name of the streams its initializers draw from
 * - streamNames: layer node -> the name of the streams it draws from in its call()
 *                (context.randomUniform, see forward.js)
 */
export function randomStreamNames(order) {
    // The name of the random streams that each layer's initializers draw from. A layer that
    // was given a name uses it. A generated name ("dense_3") depends on how many layers the
    // program created before, so a layer without a name uses its position in the model
    // instead: the same model with the same seeds then starts with the same weights. That
    // name starts with "/", which a layer name cannot contain, so that a layer named
    // "layer#2" does not draw the same numbers as the unnamed layer at position 2.
    const seedNames = new Map();
    order.forEach((layer, position) => {
        const { original } = layerState(layer);
        if (!seedNames.has(original)) {
            seedNames.set(original, layerState(original).named ? original.name : `/layer#${position}`);
        }
    });

    // The name of each layer node's random streams (context.randomUniform): its own name if it
    // was given one, its position in the model otherwise, as for the initializers. A node made
    // by share() draws numbers of its own.
    const streamNames = new Map(order.map((layer, position) => [layer, layerState(layer).named ? layer.name : `/layer#${position}`]));
    return { seedNames, streamNames };
}

/**
 * The number of inputs a layer takes, if its class says (`static inputCount`), or undefined.
 * The count belongs to the call() it describes: it is declared by the class whose call() runs,
 * or by a subclass of it. A subclass that overrides call() is not held to the count of the
 * class it extends (static fields are inherited, so this is not simply `inputCount`).
 */
export function declaredInputCount(layer) {
    for (let type = layer.constructor; typeof type === "function" && type !== Layer; type = Object.getPrototypeOf(type)) {
        if (Object.hasOwn(type, "inputCount")) {
            return type.inputCount;
        }
        if (Object.hasOwn(type.prototype ?? {}, "call")) {
            return undefined;
        }
    }
    return undefined;
}
