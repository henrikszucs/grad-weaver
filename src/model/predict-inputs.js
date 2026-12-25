// The inputs of a prediction: predict() takes a tensor for every model input its outputs depend
// on, and null in the place of any other (a GAN's real images, which only its objectives read).

import { neededNodes } from "../core/runtime/step.js";

const INPUT = "input:";
// Per prediction step ({ fetches }): which of the model inputs it reads.
const needed = new WeakMap();

/**
 * Which model inputs the prediction step `name` ("predict", "predictMaster") of `built` depends
 * on: a boolean per input, in the inputs' order.
 */
export function neededInputs(built, name = "predict") {
    const step = name === "predictMaster" ? built.master.predict : built.predict;
    if (!needed.has(step)) {
        const read = new Set([...neededNodes(step.fetches, [])].filter((node) => node.op === "input").map((node) => node.attrs.name));
        needed.set(step, built.inputNames.map((input) => read.has(input)));
    }
    return needed.get(step);
}

/**
 * What predict() was given (`input`: a tensor, or an array with one tensor or null per model
 * input) as one entry per model input, null where none is given. Throws where the count is not
 * the model's, or where an input that the outputs depend on is null. A tensor alone is the one
 * input the outputs depend on.
 */
export function predictInputs(built, name, input) {
    const { inputNames } = built;
    const reads = neededInputs(built, name);
    const label = (position) => `"${inputNames[position].slice(INPUT.length)}"`;
    if (!Array.isArray(input)) {
        if (inputNames.length === 1) {
            return [input];
        }
        const wanted = reads.flatMap((read, position) => (read ? [position] : []));
        if (wanted.length !== 1) {
            throw new RangeError(`predict() needs ${inputNames.length} input tensor(s) as an array, but got one tensor: the outputs depend on the inputs ${wanted.map(label).join(", ")}.`);
        }
        return inputNames.map((_, position) => (position === wanted[0] ? input : null));
    }
    if (input.length !== inputNames.length) {
        throw new RangeError(`predict() needs ${inputNames.length} input tensor(s), but got ${input.length}. An input that the outputs do not depend on may be null.`);
    }
    return input.map((tensor, position) => {
        if (tensor === null && reads[position]) {
            throw new TypeError(`predict(): model input ${label(position)} (position ${position}) is null, but the outputs depend on it.`);
        }
        return tensor;
    });
}

/**
 * What predict() resolves to for the `input` it was given: every output for an array, the first
 * for one tensor. The other outputs of a model with several are freed here: the caller, who
 * never gets them, could not.
 */
export function predictOutputs(input, outputs) {
    if (Array.isArray(input)) {
        return outputs;
    }
    outputs.slice(1).forEach((output) => output.dispose());
    return outputs[0];
}
