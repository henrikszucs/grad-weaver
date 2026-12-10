// model.decoder(): the steps of generation without the choice of tokens, for the caller's own
// (beam search, constrained output). A Decoder feeds steps and gives the model outputs after the
// last; its calls run in the model's call queue, in order with the model's others.

import { Tensor } from "../../core/tensor/index.js";
import { Stepper } from "./stepper.js";

export class Decoder {
    #stepper;
    #queue;
    #disposed = false;

    /** Use model.decoder(). */
    constructor(built, runner, queue) {
        this.#stepper = new Stepper(built, runner);
        this.#queue = queue;
    }

    // Steps fed since the start or reset(); after a full context, those it started again from.
    get position() {
        return this.#stepper.position;
    }

    /**
     * Feeds steps of the model input: a tensor [batch, steps, ...], an array of tokens (one
     * sequence) or an array of such arrays of one length. Resolves to the model outputs after
     * the last step, without the steps dimension, on the host: a tensor where the model has one
     * output, else an array. The caller owns them.
     */
    feed(steps) {
        return this.#enqueue(async () => {
            const { values, count } = await valuesOf(steps, this.#stepper.step.shape.length);
            const outputs = (await this.#stepper.feed(values, count)).map(({ data, shape }) => new Tensor(data, shape));
            return outputs.length === 1 ? outputs[0] : outputs;
        });
    }

    // Forgets what was fed, and frees the states: the next feed starts at position 0.
    reset() {
        return this.#enqueue(() => this.#stepper.reset());
    }

    // Frees the states. Safe to call more than once.
    dispose() {
        if (this.#disposed) {
            return Promise.resolve();
        }
        this.#disposed = true;
        // The model's queue frees nothing once the model is gone; the states then went with it.
        return this.#queue.disposed ? Promise.resolve(this.#stepper.dispose()) : this.#queue.enqueue(() => this.#stepper.dispose());
    }

    #enqueue(task) {
        if (this.#disposed) {
            return Promise.reject(new Error("This decoder has been disposed."));
        }
        return this.#queue.enqueue(task);
    }
}

// What feed() takes, as values in order and the number of steps: { values, count }. A model input
// of `stepRank` dimensions a step besides the batch takes arrays only where that is 0 (tokens).
async function valuesOf(steps, stepRank) {
    if (steps instanceof Tensor) {
        if (steps.shape.length !== 2 + stepRank || steps.shape[1] < 1) {
            throw new RangeError(`feed() takes a tensor [batch, steps, ...] of ${2 + stepRank} dimensions, but got [${steps.shape.join(", ")}].`);
        }
        return { "values": await steps.data(), "count": steps.shape[1] };
    }
    const isTokens = (tokens) => (Array.isArray(tokens) || ArrayBuffer.isView(tokens)) && tokens.length > 0 && Array.prototype.every.call(tokens, Number.isFinite);
    if (stepRank === 0 && isTokens(steps)) {
        return { "values": Array.from(steps), "count": steps.length };
    }
    if (stepRank === 0 && Array.isArray(steps) && steps.length > 0 && steps.every(isTokens) && steps.every((tokens) => tokens.length === steps[0].length)) {
        return { "values": steps.flatMap((tokens) => Array.from(tokens)), "count": steps[0].length };
    }
    throw new TypeError(stepRank === 0
        ? "feed() takes a tensor [batch, steps], an array of tokens, or an array of such arrays of one length."
        : "feed() takes a tensor [batch, steps, ...] of the model input's steps.");
}
