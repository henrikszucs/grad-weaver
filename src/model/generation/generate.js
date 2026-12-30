// model.generate(): writes tokens after a prompt, one at a time, with a Stepper (stepper.js) and
// the sampling of sampling.js, or with `beams` by beam search (beams.js), for one prompt or
// several of one length, and of a model that writes one of several inputs, with the held inputs
// (`inputs`, held.js).

import { requireOptions } from "../../core/options.js";
import { Random } from "../../core/random.js";
import { beamSearch } from "./beams.js";
import { isTokens, sampleToken, samplingOptions } from "./sampling.js";

// The prompts of generate(): an array of tokens, or an array of such arrays of one length.
// Returns { sequences, single }.
function promptsOf(prompt) {
    if (isTokens(prompt)) {
        return { "sequences": [Array.from(prompt)], "single": true };
    }
    if (Array.isArray(prompt) && prompt.length > 0 && prompt.every(isTokens) && prompt.every((tokens) => tokens.length === prompt[0].length)) {
        return { "sequences": prompt.map((tokens) => Array.from(tokens)), "single": false };
    }
    throw new TypeError("generate(): the prompt must be a non-empty array of tokens (integers), or an array of such arrays of one length.");
}

// Checks the options of beam search, used where `beams` is above 1.
function checkSearch({ beams = 1, lengthPenalty = 1, earlyStopping = false }) {
    if (!Number.isInteger(beams) || beams < 1) {
        throw new TypeError("generate(): \"beams\" must be the number of beams, an integer from 1 up (1 draws, or takes the best).");
    }
    if (typeof lengthPenalty !== "number" || !Number.isFinite(lengthPenalty)) {
        throw new TypeError("generate(): \"lengthPenalty\" must be a number: the power of the length that a finished sequence's score is divided by.");
    }
    if (earlyStopping !== true && earlyStopping !== false && earlyStopping !== "never") {
        throw new TypeError("generate(): \"earlyStopping\" must be true, false or \"never\".");
    }
    return beams;
}

/**
 * Writes tokens after `prompt` with `stepper` (fed from its start), with `options` (see
 * GenerateOptions in src/types/model.d.ts); `generation` is the runner's part for it
 * (runner-generation.js), for beam search. Resolves to the tokens written: an array, or one per
 * prompt. A sequence ends at `length` tokens or at a stop token, which it leaves out.
 */
export async function generate(stepper, prompt, options = {}, generation = null) {
    requireOptions(options, ["length", "temperature", "topK", "topP", "seed", "stop", "onToken", "scores", "weights", "inputs", "beams", "lengthPenalty", "earlyStopping"], "The options of generate()");
    const { length, stop = [], onToken } = options;
    if (!Number.isInteger(length) || length < 1) {
        throw new TypeError("generate(): \"length\" must be the number of tokens to write, an integer from 1 up.");
    }
    const stops = new Set(Array.isArray(stop) ? stop : [stop]);
    if (![...stops].every(Number.isInteger)) {
        throw new TypeError("generate(): \"stop\" must be a token (an integer) or an array of them.");
    }
    if (onToken !== undefined && typeof onToken !== "function") {
        throw new TypeError("generate(): \"onToken\" must be a function.");
    }
    const beams = checkSearch(options);
    const { sequences, single } = promptsOf(prompt);
    if (stepper.step.shape.length !== 0) {
        throw new TypeError("generate() writes tokens: the model input must be [batch, steps] of tokens. A decoder() takes other inputs.");
    }
    if (beams > 1) {
        const written = await beamSearch(stepper, generation, sequences, { ...options, beams, stops });
        return single ? written[0] : written;
    }
    const sampling = samplingOptions(options);
    const random = new Random(sampling.seed, "generate");
    stepper.reset();
    let [scores] = await stepper.feed(sequences.flat(), sequences[0].length, options.inputs, "generate()");
    if (scores.shape.length !== 2) {
        throw new TypeError(`generate() needs scores of the tokens: the model's first output must be [batch, steps, tokens], but a step of it is [${scores.shape.slice(1).join(", ")}].`);
    }
    const count = scores.shape[1];
    const written = sequences.map(() => []);
    const done = sequences.map(() => false);
    for (let step = 0; step < length; step++) {
        // A finished sequence is fed 0, which nothing reads.
        const tokens = sequences.map((_, index) => (done[index] ? null : sampleToken(scores.data, index * count, count, sampling, random)));
        tokens.forEach((token, index) => {
            if (token !== null && stops.has(token)) {
                done[index] = true;
                tokens[index] = null;
            } else if (token !== null) {
                written[index].push(token);
            }
        });
        if (onToken && tokens.some((token) => token !== null)) {
            await onToken(single ? tokens[0] : tokens, step);
        }
        if (done.every(Boolean) || step === length - 1) {
            break;
        }
        [scores] = await stepper.feed(tokens.map((token) => token ?? 0), 1);
    }
    return single ? written[0] : written;
}
