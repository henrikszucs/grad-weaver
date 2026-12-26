// The decoding pass of a model built with `generation` (see "Text generation" in
// docs/plans/done/2026-12-10-training-essentials.md): every layer's decode() once, on one step of the
// input written, [batch, 1, ...], at a position, with the states that the steps before it left
// (attention's keys and values, a recurrent layer's states) as inputs, and the states it leaves
// as outputs. What generation.js runs token by token. Of a model of several inputs (`generation:
// { input }`), the layers that do not depend on the input written run once per sequence, and what
// the pass reads of them is held (held.js).

import { BATCH } from "../../core/graph/batch.js";
import { formatShape, sameShape } from "../../core/graph/shape.js";
import { layerState } from "../../layers/layer.js";
import { NOT_STEPWISE } from "../../layers/options.js";
import { contextOf, outputsOf, producedList } from "./forward.js";
import { heldValues, steppingLayers } from "./held.js";
import { withScope } from "./scope.js";

// The graph input of the position of a decoding step: an int32 scalar, counted from 0.
export const DECODE_POSITION = "decode:position";

// The graph input of a decoding step's part of the model input `inputName` ("input:<layer>").
const decodeInput = (inputName) => `decode:${inputName}`;

/** The name of the model input ("input:<layer>") that a model's `decoding` part steps through. */
export const modelInputOf = (decoding) => decoding.input.slice("decode:".length);

/**
 * The model input that a model that generates writes, checked: `written`, the layer its
 * `generation` names ({ input }), or null for `true`, which writes the one input of `inputs`. Of a
 * model with phases (`phased`), `inputs` are those its outputs depend on: the objectives may read
 * others. The input written is of steps (its first dimension).
 */
export function writtenInput(inputs, written, phased = false) {
    if (written === null && inputs.length !== 1) {
        const hint = "name the one written with \"generation\": { \"input\": ... }";
        throw new TypeError(phased
            ? `model.create(): with "generation", the model's outputs depend on one input (its sequences), but they depend on ${inputs.length}${inputs.length > 0 ? `: ${inputs.map((input) => `"${input.name}"`).join(", ")}; ${hint}` : ""}.`
            : `model.create(): with "generation", the model takes one input (its sequences), but it takes ${inputs.length}: ${hint}.`);
    }
    const input = written ?? inputs[0];
    if (!inputs.includes(input)) {
        throw new TypeError(`model.create(): "generation" writes "${input.name}", but the model's outputs do not depend on it.`);
    }
    if (layerState(input).input.shape.length === 0) {
        throw new TypeError(`model.create(): with "generation", the model input written must be sequences [batch, steps, ...], but "${input.name}" has no steps.`);
    }
    return input;
}

/**
 * Emits the decoding pass through `layers` (what build() in index.js knows of them, with
 * `written`, the input layer written, and `heldInputs`, the names of the model inputs held),
 * with `prefilled`, the values that the inference pass gave each layer's states (layer -> name ->
 * value, see context.prefill()), and `inference`, the inference pass's outputs of each layer.
 * Returns the model's `decoding` part: { input, position, window, outputs, states, prefill,
 * held }: the graph inputs of the step and of the position; the steps a layer can look back over
 * (the context, where a layer reads the position, else null); the outputs [batch, 1, ...]; each
 * state { input, output }, the graph input it is fed and the value the step leaves; for the
 * prompt, each state's value of the inference pass in the same order, or null where one has none,
 * of another shape or dtype; and only where something is held, `held` (held.js).
 */
export function emitDecodingPass(graph, ops, { order, written, heldInputs, placeholders, outputs, streamNames }, prefilled, inference) {
    const { shape, dtype } = layerState(written).input;
    const length = shape[0];
    const input = decodeInput(placeholders.get(written).node.attrs.name);
    const start = graph.nodes.length;
    // Inputs of the model, not of a layer.
    const { step, position } = withScope(graph, null, () => ({
        "step": ops.input(input, [BATCH, 1, ...shape.slice(1)], dtype),
        "position": ops.input(DECODE_POSITION, [], "int32")
    }));
    const stepping = steppingLayers(order, written);
    outputs.forEach(({ layer }, index) => {
        if (!stepping.has(layer)) {
            throw new TypeError(`model.create(): with "generation", every output depends on the input written, "${written.name}", but output ${index} ("${layer.name}") does not.`);
        }
    });
    const held = heldValues(graph, ops, { inference, prefilled, "writtenInput": placeholders.get(written) });
    let positional = false;
    const states = [];
    const prefill = [];
    const results = new Map();
    // What a layer of the pass is given: the step, the outputs of the layers before it that step,
    // and what it reads of those that do not, held.
    const inputsOf = (layer) => (layer === written ? [step] : layerState(layer).sources.map(({ "layer": source, index }) => {
        if (!stepping.has(source)) {
            return held.output(source, index);
        }
        const produced = results.get(source);
        if (index >= produced.length) {
            throw new RangeError(`Layer "${layer.name}" uses output ${index} of "${source.name}", which has ${produced.length} output(s).`);
        }
        return produced[index];
    }));
    for (const layer of order.filter((each) => stepping.has(each))) {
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
            },
            "isHeld": held.isHeld,
            "held": (name) => held.named(layer, name)
        });
        let produced;
        try {
            produced = withScope(graph, layer.name, () => layer.decode(inputsOf(layer), ops, context));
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
    const part = held.part(start, heldInputs);
    return {
        input,
        "position": DECODE_POSITION,
        "window": positional ? length : null,
        "outputs": outputsOf(outputs, results),
        states,
        "prefill": prefill.includes(null) ? null : prefill,
        ...(part.inputs.length > 0 || part.values.length > 0 ? { "held": part } : {})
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
 * `output` maps the model outputs, `value` the states, their prefill and the values held. Null
 * stays null; `held` is there only where it was.
 */
export function mapDecoding(decoding, { value, output = value }) {
    if (decoding === null || decoding === undefined) {
        return null;
    }
    const { held } = decoding;
    return {
        "input": decoding.input,
        "position": decoding.position,
        "window": decoding.window,
        "outputs": decoding.outputs.map(output),
        "states": decoding.states.map((state) => ({ "input": state.input, "output": value(state.output) })),
        "prefill": decoding.prefill?.map(value) ?? null,
        ...(held === undefined ? {} : { "held": { "inputs": [...held.inputs], "values": held.values.map((each) => ({ "input": each.input, "value": value(each.value) })) } })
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
    const held = decoding.held?.values ?? [];
    return {
        "inputs": [decoding.input, decoding.position, ...decoding.states.map((state) => state.input), ...held.map((each) => each.input)],
        "values": [...decoding.outputs, ...decoding.states.map((state) => state.output), ...(decoding.prefill ?? []), ...held.map((each) => each.value)]
    };
}

/**
 * True if the decoding description of a file (undefined where the model does not generate) fits
 * a model of `outputCount` outputs and the model inputs `inputNames`, with `isRef` the check of a
 * value.
 */
export function checkDecoding(decoding, outputCount, inputNames, isRef) {
    if (decoding === undefined) {
        return true;
    }
    const isName = (name) => typeof name === "string";
    const { input, position, window, outputs, states, prefill, held } = decoding ?? {};
    return isName(input) && isName(position) && (window === null || (Number.isInteger(window) && window > 0))
        && Array.isArray(outputs) && outputs.length === outputCount && outputs.every(isRef)
        && Array.isArray(states) && states.every((state) => isName(state?.input) && isRef(state.output))
        && (prefill === null || (Array.isArray(prefill) && prefill.length === states.length && prefill.every(isRef)))
        && (held === undefined || (Array.isArray(held?.inputs) && held.inputs.every((name) => inputNames.includes(name) && name !== modelInputOf(decoding))
            && Array.isArray(held.values) && held.values.every((each) => isName(each?.input) && isRef(each.value))));
}
