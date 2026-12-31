// The passes through the layers: emitPass() emits the ops of every layer once, for training
// or for inference, with the context a layer's call() gets (training, addLoss(),
// randomUniform()). The first pass also builds each layer, when its input shapes are known.

import { getDType } from "../../core/dtype/index.js";
import { isBatch } from "../../core/graph/batch.js";
import { SymbolicTensor } from "../../core/graph/graph.js";
import { validateShape } from "../../core/graph/shape.js";
import { requireOptions } from "../../core/options.js";
import { requireSeed } from "../../core/random.js";
import { layerState, RANDOM_STREAM } from "../../layers/layer.js";
import { declaredInputCount } from "./layers.js";
import { withScope } from "./scope.js";

// The graph input that random numbers are drawn for (context.randomUniform): a uint32 scalar,
// which the model feeds with the number of training steps so far. Created by the first draw.
export const RANDOM_STEP = "random:step";

// The graph input RANDOM_STEP, created by the first draw.
function randomStep(graph, ops) {
    if (!graph.inputs.has(RANDOM_STEP)) {
        // An input of the model, not of the layer that happens to draw first.
        withScope(graph, null, () => ops.input(RANDOM_STEP, [], "uint32"));
    }
    return graph.inputs.get(RANDOM_STEP);
}

// What a layer's call() gets besides its inputs. Each draw of a layer node, uniform or normal, is
// a stream of its own: "<node>:random0", "<node>:random1", ... in the order of its draws, where
// <node> is the node's `streamName` (see randomStreamNames() in layers.js). With `prefill`, a
// function, the context has prefill(name, value) too, for a layer to say what its decoding state
// `name` starts from after this pass (see decoding.js).
export function contextOf(graph, ops, streamName, training, addLoss, prefill = null) {
    let draws = 0;
    // The options of a draw: { seed }, and no other (a misspelt one would be a seed of 0).
    const requireDrawOptions = (op, options) => requireOptions(options, ["seed"], `${op}() options`);
    // The node's next stream, for a draw of `op`: { step, seed, stream }.
    const next = (op, options) => {
        requireDrawOptions(op, options);
        const seed = requireSeed(options.seed ?? 0, `The "seed" of ${op}()`);
        return { "step": randomStep(graph, ops), seed, "stream": `${streamName}:random${draws++}` };
    };
    // A draw of `op` (randomUniform or randomNormal) from the node's next stream.
    const draw = (op) => (shape, options = {}) => {
        requireDrawOptions(op, options);
        const resolved = validateShape(shape, { "allowBatch": true });
        const { step, seed, stream } = next(op, options);
        return ops[op](step, [...resolved], seed, stream);
    };
    return Object.freeze({
        training, addLoss, "randomUniform": draw("randomUniform"), "randomNormal": draw("randomNormal"),
        [RANDOM_STREAM]: (options = {}) => next("randomUniform", options),
        ...(prefill === null ? {} : { prefill })
    });
}

/**
 * What a layer of a pass is given: its graph input (`placeholders`: input layer -> value), or the
 * outputs of its sources that the pass made already (`results`: layer -> its outputs).
 */
export function layerInputsOf(layer, placeholders, results) {
    const state = layerState(layer);
    if (state.input) {
        return [placeholders.get(layer)];
    }
    return state.sources.map(({ "layer": source, index }) => {
        const produced = results.get(source);
        if (index >= produced.length) {
            throw new RangeError(`Layer "${layer.name}" uses output ${index} of "${source.name}", which has ${produced.length} output(s).`);
        }
        return produced[index];
    });
}

/** What a layer's call() or decode() (`method`) returned, as a list of values; checked. */
export function producedList(graph, layer, produced, method) {
    const list = Array.isArray(produced) ? produced : [produced];
    if (list.length === 0 || !list.every((value) => value instanceof SymbolicTensor && value.graph === graph)) {
        throw new TypeError(`Layer "${layer.name}": ${method} must return a value made with the op builder, or an array of them.`);
    }
    return list;
}

/**
 * The model outputs (`outputs`, each { layer, index }) of a pass's `results`.
 */
export function outputsOf(outputs, results) {
    return outputs.map(({ layer, index }) => {
        const produced = results.get(layer);
        if (index >= produced.length) {
            throw new RangeError(`Output ${index} of layer "${layer.name}" does not exist; it has ${produced.length} output(s).`);
        }
        return produced[index];
    });
}

/**
 * The term of a trained variable with a regularizer: of the weight as the layers use it, a narrow
 * one rounded, but calculated in the dtype it is kept in, whose sums do not overflow or round away.
 */
function regularizerTerm(ops, { variable, regularizer }) {
    const weight = ops.read(variable);
    const term = regularizer.call(weight.dtype === variable.masterDType ? weight : ops.cast(weight, variable.masterDType), ops);
    if (!(term instanceof SymbolicTensor) || term.shape.length !== 0 || getDType(term.dtype).kind !== "float") {
        throw new TypeError(`The regularizer of "${variable.name}" must return a scalar float value, made with the op builder.`);
    }
    return term;
}

/**
 * Emits the ops of every layer, in order: one pass through the layers, for training or not.
 * Returns the model outputs, the extra loss terms that layers added, the calls that assigned a
 * variable (`calls`), each layer's output shapes, and each layer's outputs (`results`: layer ->
 * values). The layers are what
 * build() (index.js) knows of them:
 * - order:        the layer nodes, each after the nodes that feed it (orderLayers())
 * - placeholders: model input layer -> its graph input
 * - outputs:      the model outputs, as { layer, index }
 * - seedNames, streamNames: the names of their random streams (randomStreamNames())
 * - taken:        the layers the build has taken; a layer that this pass builds is added
 * - frozen:       the names of the variables that freezing a layer froze (Layer.addVariable())
 * With `prefill` (the inference pass of a model that generates), each layer's context.prefill(name,
 * value) calls prefill(layer, name, value).
 */
export function emitPass(graph, ops, { order, placeholders, outputs, predictions = null, seedNames, streamNames, taken, frozen }, training, prefill = null) {
    const extraLosses = [];
    const addLoss = (value) => {
        if (!(value instanceof SymbolicTensor) || value.shape.length !== 0 || getDType(value.dtype).kind !== "float") {
            throw new TypeError("addLoss() takes a scalar float value of the graph.");
        }
        extraLosses.push(value);
    };
    const results = new Map();
    // The layer nodes whose call() assigned a variable (BatchNormalization's averages), each with
    // the range of its nodes in the graph and its outputs: what chainedAssigns() (updates.js)
    // orders the updates of a shared layer by.
    const calls = [];
    // The regularized variables of the layer being built. The first pass, which trains, builds the
    // layers, so each variable gets its term once, also where its layer is shared.
    const regularized = [];
    for (const layer of order) {
        const state = layerState(layer);
        const layerInputs = layerInputsOf(layer, placeholders, results);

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
            // `taken`: a layer that holds another builds it into the model too (buildInner()).
            originalState.building = { graph, "seedName": seedNames.get(state.original), taken, regularized, frozen };
            // Taken before build() runs: if it fails, the layer is given back.
            originalState.built = true;
            taken.push(originalState);
            try {
                state.original.build(layerInputs.map((input) => input.shape.filter((dimension) => !isBatch(dimension))));
            } finally {
                originalState.building = null;
            }
        }

        const layerPrefill = prefill === null ? null : (name, value) => prefill(layer, name, value);
        const start = graph.nodes.length;
        const produced = withScope(graph, layer.name, () => layer.call(layerInputs, ops, contextOf(graph, ops, streamNames.get(layer), training, addLoss, layerPrefill)));
        results.set(layer, producedList(graph, layer, produced, "call()"));
        if (graph.nodes.slice(start).some((node) => node.op === "assign")) {
            calls.push({ layer, start, "end": graph.nodes.length, "outputs": results.get(layer) });
        }
        withScope(graph, layer.name, () => regularized.splice(0).forEach((each) => addLoss(regularizerTerm(ops, each))));
    }
    const values = outputsOf(outputs, results);
    // Each output's prediction, where it has one (an importer's: see buildModel()).
    const predicted = predictions?.map((prediction) => (prediction === null ? null : outputsOf([prediction], results)[0])) ?? null;
    return { values, predicted, extraLosses, calls, "shapes": order.map((layer) => results.get(layer).map((value) => value.shape)), results };
}
