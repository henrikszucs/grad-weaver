// The passes through the layers: emitPass() emits the ops of every layer once, for training
// or for inference, with the context a layer's call() gets (training, addLoss(),
// randomUniform()). The first pass also builds each layer, when its input shapes are known.

import { getDType } from "../../core/dtype/index.js";
import { isBatch } from "../../core/graph/batch.js";
import { SymbolicTensor } from "../../core/graph/graph.js";
import { validateShape } from "../../core/graph/shape.js";
import { requireSeed } from "../../core/random.js";
import { layerState } from "../../layers/layer.js";
import { declaredInputCount } from "./layers.js";

// The graph input that random numbers are drawn for (context.randomUniform): a uint32 scalar,
// which the model feeds with the number of training steps so far. Created by the first draw.
export const RANDOM_STEP = "random:step";

// The graph input RANDOM_STEP, created by the first draw.
function randomStep(graph, ops) {
    if (!graph.inputs.has(RANDOM_STEP)) {
        // An input of the model, not of the layer that happens to draw first.
        const scope = graph.scope;
        graph.scope = null;
        try {
            ops.input(RANDOM_STEP, [], "uint32");
        } finally {
            graph.scope = scope;
        }
    }
    return graph.inputs.get(RANDOM_STEP);
}

// What a layer's call() gets besides its inputs. Each draw of a layer node is a stream of its
// own: "<node>:random0", "<node>:random1", ... in the order of its draws, where <node> is the
// node's `streamName` (see randomStreamNames() in layers.js).
function contextOf(graph, ops, streamName, training, addLoss) {
    let draws = 0;
    return Object.freeze({
        training,
        addLoss,
        "randomUniform": (shape, options = {}) => {
            if (options === null || typeof options !== "object") {
                throw new TypeError("randomUniform() options must be an object.");
            }
            const resolved = validateShape(shape, { "allowBatch": true });
            const seed = requireSeed(options.seed ?? 0, "The \"seed\" of randomUniform()");
            return ops.randomUniform(randomStep(graph, ops), [...resolved], seed, `${streamName}:random${draws++}`);
        }
    });
}

/**
 * Emits the ops of every layer, in order: one pass through the layers, for training or not.
 * Returns the model outputs and the extra loss terms that layers added. The layers are what
 * build() (index.js) knows of them:
 * - order:        the layer nodes, each after the nodes that feed it (orderLayers())
 * - placeholders: model input layer -> its graph input
 * - outputs:      the model outputs, as { layer, index }
 * - seedNames, streamNames: the names of their random streams (randomStreamNames())
 * - taken:        the layers the build has taken; a layer that this pass builds is added
 */
export function emitPass(graph, ops, { order, placeholders, outputs, seedNames, streamNames, taken }, training) {
    const extraLosses = [];
    const addLoss = (value) => {
        if (!(value instanceof SymbolicTensor) || value.shape.length !== 0 || getDType(value.dtype).kind !== "float") {
            throw new TypeError("addLoss() takes a scalar float value of the graph.");
        }
        extraLosses.push(value);
    };
    const results = new Map();
    for (const layer of order) {
        const state = layerState(layer);
        const layerInputs = state.input
            ? [placeholders.get(layer)]
            : state.sources.map(({ "layer": source, index }) => {
                const produced = results.get(source);
                if (index >= produced.length) {
                    throw new RangeError(`Layer "${layer.name}" uses output ${index} of "${source.name}", which has ${produced.length} output(s).`);
                }
                return produced[index];
            });

        // Layers that declare how many inputs they take are held to it, so that a source
        // that would be ignored is reported instead.
        const expected = declaredInputCount(state.original);
        if (expected !== undefined && layerInputs.length !== expected) {
            throw new RangeError(`Layer "${layer.name}" takes ${expected} input(s), but ${layerInputs.length} are connected to it.`);
        }

        // Variables are declared once, by the layer that owns them, when its input shapes
        // are first known. Shapes are passed without the batch dimension.
        const originalState = layerState(state.original);
        if (!originalState.built) {
            originalState.building = { graph, "seedName": seedNames.get(state.original) };
            // Taken before build() runs: if it fails, the layer is given back.
            originalState.built = true;
            taken.push(originalState);
            try {
                state.original.build(layerInputs.map((input) => input.shape.filter((dimension) => !isBatch(dimension))));
            } finally {
                originalState.building = null;
            }
        }

        graph.scope = layer.name;
        let produced;
        try {
            produced = layer.call(layerInputs, ops, contextOf(graph, ops, streamNames.get(layer), training, addLoss));
        } finally {
            graph.scope = null;
        }
        const list = Array.isArray(produced) ? produced : [produced];
        if (list.length === 0 || !list.every((value) => value instanceof SymbolicTensor && value.graph === graph)) {
            throw new TypeError(`Layer "${layer.name}": call() must return a value made with the op builder, or an array of them.`);
        }
        results.set(layer, list);
    }
    const values = outputs.map(({ layer, index }) => {
        const produced = results.get(layer);
        if (index >= produced.length) {
            throw new RangeError(`Output ${index} of layer "${layer.name}" does not exist; it has ${produced.length} output(s).`);
        }
        return produced[index];
    });
    return { values, extraLosses };
}
