// The decoding pass of a model built with `generation: true` (see "Text generation" in
// docs/plans/done/2026-12-10-training-essentials.md): every layer's decode() once, on one step of the
// model input, [batch, 1, ...], at a position, with the states that the steps before it left
// (attention's keys and values, a recurrent layer's states) as inputs, and the states it leaves
// as outputs. What generation.js runs token by token.

import { BATCH } from "../../core/graph/batch.js";
import { formatShape, sameShape } from "../../core/graph/shape.js";
import { layerState } from "../../layers/layer.js";
import { NOT_STEPWISE } from "../../layers/options.js";
import { contextOf, layerInputsOf, outputsOf, producedList } from "./forward.js";
import { withScope } from "./scope.js";

// The graph input of the position of a decoding step: an int32 scalar, counted from 0.
export const DECODE_POSITION = "decode:position";

// The graph input of a decoding step's part of the model input `inputName` ("input:<layer>").
export const decodeInput = (inputName) => `decode:${inputName}`;

/** The name of the model input ("input:<layer>") that a model's `decoding` part steps through. */
export const modelInputOf = (decoding) => decoding.input.slice("decode:".length);

/**
 * Checks the model inputs of a model that generates: one, of steps (its first dimension). Returns
 * the number of steps, the context. Of a model with phases (`phased`), `inputs` are those its
 * outputs depend on: the objectives may read others.
 */
export function generationLength(inputs, phased = false) {
    if (inputs.length !== 1) {
        throw new TypeError(phased
            ? `model.create(): with "generation", the model's outputs depend on one input (its sequences), but they depend on ${inputs.length}${inputs.length > 0 ? `: ${inputs.map((input) => `"${input.name}"`).join(", ")}` : ""}.`
            : `model.create(): with "generation", the model takes one input (its sequences), but it takes ${inputs.length}.`);
    }
    const { shape } = layerState(inputs[0]).input;
    if (shape.length === 0) {
        throw new TypeError(`model.create(): with "generation", the model input must be sequences [batch, steps, ...], but "${inputs[0].name}" has no steps.`);
    }
    return shape[0];
}

/**
 * Emits the decoding pass through `layers` (what build() in index.js knows of them), with
 * `prefilled`, the values that the inference pass gave each layer's states (layer -> name ->
 * value, see context.prefill()). Returns the model's `decoding` part:
 * { input, position, window, outputs, states, prefill }: the graph inputs of the step and of the
 * position; the steps a layer can look back over (the context, where a layer reads the position,
 * else null); the outputs [batch, 1, ...]; each state { input, output }, the graph input it is
 * fed and the value the step leaves; and for the prompt, each state's value of the inference pass
 * in the same order, or null where one has none, of another shape or dtype.
 */
export function emitDecodingPass(graph, ops, { order, inputNames, placeholders, outputs, streamNames }, prefilled) {
    const [inputName] = inputNames;
    const [inputLayer] = placeholders.keys();
    const { shape, dtype } = layerState(inputLayer).input;
    const length = shape[0];
    const input = decodeInput(inputName);
    // Inputs of the model, not of a layer.
    const { step, position } = withScope(graph, null, () => ({
        "step": ops.input(input, [BATCH, 1, ...shape.slice(1)], dtype),
        "position": ops.input(DECODE_POSITION, [], "int32")
    }));
    const stepInputs = new Map([[inputLayer, step]]);
    let positional = false;
    const states = [];
    const prefill = [];
    const results = new Map();
    for (const layer of order) {
        const own = new Map();
        const context = Object.freeze({
            ...contextOf(graph, ops, streamNames.get(layer), false, () => {}),
            get position() {
                positional = true;
                return position;
            },
            length,
            "state": (name, stateShape, stateDType) => {
                if (own.has(name)) {
                    throw new Error(`Layer "${layer.name}" asks for its state "${name}" twice.`);
                }
                const value = withScope(graph, null, () => ops.input(`decode:state:${layer.name}/${name}`, [BATCH, ...stateShape], stateDType));
                own.set(name, { value, "output": null });
                return value;
            },
            "setState": (name, value) => {
                const entry = own.get(name);
                if (entry === undefined || entry.output !== null) {
                    throw new Error(`Layer "${layer.name}" sets its state "${name}", which it did not ask for, or twice.`);
                }
                if (!sameShape(value.shape, entry.value.shape) || value.dtype !== entry.value.dtype) {
                    throw new TypeError(`Layer "${layer.name}" sets its state "${name}" to ${formatShape(value.shape)} of ${value.dtype}, but it is ${formatShape(entry.value.shape)} of ${entry.value.dtype}.`);
                }
                entry.output = value;
            }
        });
        let produced;
        try {
            produced = withScope(graph, layer.name, () => layer.decode(layerInputsOf(layer, stepInputs, results), ops, context));
        } catch (error) {
            if (error?.[NOT_STEPWISE]) {
                throw new TypeError(`model.create(): with "generation", every layer must work one step at a time, but ${error.message}.`);
            }
            throw error;
        }
        results.set(layer, producedList(graph, layer, produced, "decode()"));
        for (const [name, { value, output }] of own) {
            if (output === null) {
                throw new Error(`Layer "${layer.name}" asks for its state "${name}" but does not set it.`);
            }
            states.push({ "input": value.node.attrs.name, output });
            const given = prefilled.get(layer)?.get(name);
            prefill.push(given !== undefined && given.dtype === value.dtype && sameShape(given.shape, value.shape) ? given : null);
        }
    }
    return {
        input,
        "position": DECODE_POSITION,
        "window": positional ? length : null,
        "outputs": outputsOf(outputs, results),
        states,
        "prefill": prefill.includes(null) ? null : prefill
    };
}

/**
 * A collector of what a pass gives each layer's states (context.prefill()): { prefill(layer,
 * name, value), values (layer -> name -> value) }.
 */
export function prefillCollector() {
    const values = new Map();
    return {
        values,
        "prefill": (layer, name, value) => {
            const own = values.get(layer) ?? new Map();
            own.set(name, value);
            values.set(layer, own);
        }
    };
}

/**
 * The decoding part (of a model's parts, or of a saved description) with its values mapped:
 * `output` maps the model outputs, `value` the states and their prefill. Null stays null.
 */
export function mapDecoding(decoding, { value, output = value }) {
    if (decoding === null || decoding === undefined) {
        return null;
    }
    return {
        "input": decoding.input,
        "position": decoding.position,
        "window": decoding.window,
        "outputs": decoding.outputs.map(output),
        "states": decoding.states.map((state) => ({ "input": state.input, "output": value(state.output) })),
        "prefill": decoding.prefill?.map(value) ?? null
    };
}

/**
 * Of a decoding part (or description), or null: the names of the graph inputs it is fed, and
 * the values it gives.
 */
export function decodingNodes(decoding) {
    if (decoding === null || decoding === undefined) {
        return { "inputs": [], "values": [] };
    }
    return {
        "inputs": [decoding.input, decoding.position, ...decoding.states.map((state) => state.input)],
        "values": [...decoding.outputs, ...decoding.states.map((state) => state.output), ...(decoding.prefill ?? [])]
    };
}

/**
 * True if the decoding description of a file (undefined where the model does not generate) fits
 * a model of `outputCount` outputs, with `isRef` the check of a value.
 */
export function checkDecoding(decoding, outputCount, isRef) {
    if (decoding === undefined) {
        return true;
    }
    const isName = (name) => typeof name === "string";
    const { input, position, window, outputs, states, prefill } = decoding ?? {};
    return isName(input) && isName(position) && (window === null || (Number.isInteger(window) && window > 0))
        && Array.isArray(outputs) && outputs.length === outputCount && outputs.every(isRef)
        && Array.isArray(states) && states.every((state) => isName(state?.input) && isRef(state.output))
        && (prefill === null || (Array.isArray(prefill) && prefill.length === states.length && prefill.every(isRef)));
}
