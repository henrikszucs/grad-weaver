// model.decoder(): the steps of generation without the choice of tokens, for the caller's own
// (beam search, constrained output). A Decoder feeds steps and gives the model outputs after the
// last, and of a model that writes one of several inputs takes the held inputs with the first
// steps (held.js); reorder() moves the rows of its states, for a search that follows its beams.
// Its calls run in the model's call queue, in order with the model's others.

import { requireOptions } from "../../core/options.js";
import { Tensor } from "../../core/tensor/index.js";
import { isTokens } from "./sampling.js";
import { Stepper } from "./stepper.js";

export class Decoder {
    #stepper;
    #queue;
    #disposed = false;

    /** Use model.decoder(). */
    constructor(built, runner, queue) {
        this.#stepper = new Stepper(built, runner.generation);
        this.#queue = queue;
    }

    // Steps fed since the start or reset(); after a full context, those it started again from.
    get position() {
        return this.#stepper.position;
    }

    /**
     * Feeds steps of the input written: a tensor [batch, steps, ...], an array of tokens (one
     * sequence) or an array of such arrays of one length; with the first steps, options.inputs,
     * the held inputs of a model that holds some. Resolves to the model outputs after the last
     * step, without the steps dimension, on the host: a tensor where the model has one output,
     * else an array. The caller owns them.
     */
    feed(steps, options = {}) {
        return this.#enqueue(async () => {
            requireOptions(options, ["inputs"], "The options of feed()");
            const { values, count } = await valuesOf(steps, this.#stepper.step.shape);
            const outputs = (await this.#stepper.feed(values, count, options.inputs, "feed()")).map(({ data, shape, dtype }) => new Tensor(data, shape, { dtype }));
            return outputs.length === 1 ? outputs[0] : outputs;
        });
    }

    /**
     * Row i of every state from now on is row rows[i] of what it was, for a search of one's own
     * that follows its beams: the batch becomes rows.length, and rows may repeat and drop.
     */
    reorder(rows) {
        return this.#enqueue(() => this.#stepper.reorder(rows, "reorder()"));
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
// whose step has the shape `step` (besides the batch and the steps) takes arrays only where that
// is [] (tokens), and a tensor only of that step's shape: one of other dimensions with as many
// values would be read as other sequences.
async function valuesOf(steps, step) {
    const stepRank = step.length;
    if (steps instanceof Tensor) {
        if (steps.shape.length !== 2 + stepRank || steps.shape[1] < 1 || step.some((size, axis) => steps.shape[2 + axis] !== size)) {
            throw new RangeError(`feed() takes a tensor [batch, steps${step.map((size) => `, ${size}`).join("")}], but got [${steps.shape.join(", ")}].`);
        }
        return { "values": await steps.data(), "count": steps.shape[1] };
    }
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
