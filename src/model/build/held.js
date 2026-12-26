// What a model that writes one of several inputs holds through its decoding pass (`generation:
// { input }`, decoding.js). The layers that do not depend on the input written (an encoder, a
// source's padding mask) run once per sequence, in the inference pass, and not in the decoding
// pass. Each of their outputs that a layer of the pass reads is a graph input of the pass,
// "decode:held:<layer>#<output>", and so is each value that a layer of the pass holds
// (context.held(): a cross-attention's keys and values, which its call() gave context.prefill()),
// "decode:held:<layer>/<name>". The inference pass's value feeds it, the same at every step. A
// model input that a layer of the pass reads is the model input itself, fed at every step.

import { BATCH } from "../../core/graph/batch.js";
import { formatShape } from "../../core/graph/shape.js";
import { neededNodes } from "../../core/runtime/step.js";
import { layerState } from "../../layers/layer.js";
import { withScope } from "./scope.js";

/** The layers of `order` that depend on the input layer `written`, which steps: a Set. */
export function steppingLayers(order, written) {
    const stepping = new Set();
    for (const layer of order) {
        const state = layerState(layer);
        if (layer === written || (!state.input && state.sources.some((source) => stepping.has(source.layer)))) {
            stepping.add(layer);
        }
    }
    return stepping;
}

/**
 * The values held through a decoding pass, made as its layers ask for them, with `inference` the
 * inference pass's outputs of each layer, `prefilled` what each layer's call() gave
 * context.prefill() (layer -> name -> value), and `writtenInput` the graph input of the input
 * written. Returns { output(layer, index), named(layer, name), isHeld(value), part(start,
 * inputs) }: the graph input that stands for output `index` of a layer that does not step, or for
 * the value `name` that a layer holds; whether a value is one of them; and the decoding part's
 * `held`, { inputs, values }: the model inputs that are held, `inputs`, and each { input, value }
 * that the pass's nodes from `start` on read, the graph input and the inference pass's value.
 */
export function heldValues(graph, ops, { inference, prefilled, writtenInput }) {
    // Graph input name -> { symbolic, value }; and the model inputs read as they are.
    const made = new Map();
    const inputs = new Set();
    const make = (name, value, what) => {
        if (!made.has(name)) {
            if (value.shape[0] !== BATCH) {
                throw new RangeError(`model.create(): with "generation", what does not depend on the input written is held through the decoding pass, with the batch dimension first, but ${what} is ${formatShape(value.shape)}.`);
            }
            made.set(name, { "symbolic": withScope(graph, null, () => ops.input(name, value.shape, value.dtype)), value });
        }
        return made.get(name).symbolic;
    };
    return {
        "output": (layer, index) => {
            const produced = inference.get(layer);
            if (index >= produced.length) {
                throw new RangeError(`A layer uses output ${index} of "${layer.name}", which has ${produced.length} output(s).`);
            }
            if (produced[index].node.op === "input") {
                inputs.add(produced[index]);
                return produced[index];
            }
            return make(`decode:held:${layer.name}#${index}`, produced[index], `output ${index} of "${layer.name}"`);
        },
        "named": (layer, name) => {
            const value = prefilled.get(layer)?.get(name);
            if (value === undefined) {
                throw new Error(`Layer "${layer.name}" holds "${name}" through the decoding pass, but its call() gave context.prefill() no value of that name.`);
            }
            if (neededNodes([value], []).has(writtenInput.node)) {
                throw new Error(`Layer "${layer.name}" holds "${name}" through the decoding pass, but it depends on the input written, which changes at every step.`);
            }
            return make(`decode:held:${layer.name}/${name}`, value, `"${name}" of "${layer.name}"`);
        },
        "isHeld": (value) => inputs.has(value) || [...made.values()].some(({ symbolic }) => symbolic === value),
        "part": (start, inputs) => {
            const read = new Set(graph.nodes.slice(start).flatMap((node) => node.inputs.map((input) => input.node)));
            const values = [...made].filter(([, { symbolic }]) => read.has(symbolic.node)).map(([input, { value }]) => ({ input, value }));
            return { inputs, values };
        }
    };
}
