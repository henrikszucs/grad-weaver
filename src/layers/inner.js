// What the layers that hold another inside them (TimeDistributed, Bidirectional) share: the check
// that a layer they hold is a layer of its own (requireOwnLayer), and buildInner(), which builds
// it within the build() of the layer that holds it.

import { layerState } from "./layer.js";

/**
 * Checks that `layer`, which `owner` holds, is a layer of its own: not connected, not a model
 * input, and not made by share(); returns it. `option` names it in the message, where the owner
 * is created; without one (buildInner(), where the model is built), the message names the layer.
 */
export function requireOwnLayer(owner, layer, option) {
    const state = layerState(layer);
    if (state.original !== layer || state.sources.length > 0 || state.input) {
        const which = option === undefined ? ` holds layer "${layer.name}", which` : `: its "${option}"`;
        throw new TypeError(`Layer "${owner.name}"${which} must be a layer of its own: not connected, not a model input, and not made by share().`);
    }
    return layer;
}

/**
 * For a layer that holds another inside it (TimeDistributed, Bidirectional): builds `inner`
 * within the build() of `outer`, with the input shapes `inputShapes`. The inner layer's variables
 * are named after the outer one ("<outer>/<path>/kernel", where `path` is the inner layer's name
 * unless given), its initializers draw from streams of the outer one's (named `stream`: a layer
 * that holds two gives each its own), and it belongs to the model as long as the outer layer
 * does. It must be a layer of its own: not connected, not a model input, not made by share(),
 * and not part of a model already.
 */
export function buildInner(outer, inner, inputShapes, { path = inner.name, stream = "layer" } = {}) {
    const original = layerState(outer).original;
    const outerState = layerState(original);
    const building = outerState.building;
    if (!building) {
        throw new Error(`Layer "${outer.name}": buildInner() can only be called inside build().`);
    }
    requireOwnLayer(outer, inner);
    const state = layerState(inner);
    if (state.built) {
        throw new Error(`Layer "${inner.name}" is already part of a model. Create a new layer for "${outer.name}" to hold.`);
    }
    state.building = {
        "graph": building.graph,
        "seedName": `${building.seedName}/${stream}`,
        "prefix": `${building.prefix ?? outerState.name}/${path}`,
        "taken": building.taken,
        "regularized": building.regularized,
        "frozen": building.frozen
    };
    state.built = true;
    state.wrapper = original;
    state.prefix = state.building.prefix;
    building.taken.push(state);
    try {
        inner.build(inputShapes);
    } finally {
        state.building = null;
    }
}
